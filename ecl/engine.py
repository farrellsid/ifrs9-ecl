"""A10: the IFRS 9 expected-credit-loss engine, §2.5 staging, and the A21 refreshed-FICO SICR.

Three pure functions carry the arithmetic tests/acceptance/test_engine.py pins:

    stage(...)      the §2.5 staging decision for one loan at the 2019-03 snapshot
    ecl_loan(...)   PD x LGD x EAD discounted at the loan's own rate, over 12 months
                    (stage 1), the remaining life (stage 2), or LGD x EAD (stage 3)
    weighted(...)   probability-weighted scenario ECL (IFRS 9 5.5.17); A11/A12 supply the
                    scenarios, this only does the weighting and validates the weights

`run()` applies them to every Lending Club loan still on the book at 2019-03. It fits nothing:
it loads the already-committed M0 hazards (data/processed/models/m0.pkl), the LGD
mixture (results/lgd_fit.json) and the macro ladder's UR coefficient
(results/g2.json), so ecl.gate.require_preregistered has nothing to gate here --
every model it reads was itself fitted behind that gate.

Hazards are always read through M0Model.predict_hazards, never through model.default.predict /
model.prepay.predict: each cause's design legitimately lacks the age levels outside its risk set
(default below age k, prepay in a contract's last 3 months), and the raw GLM would silently fall
back to its reference age there instead of returning the structural zero.

What the k-month dating lag does to a 12-month number, carried forward from the M0 fit and repeated in
results/ecl.md: §2.2 dates a default at (last payment | settlement flag | issue month) + k, so no
default can be dated before loan age k and the whole default curve sits k months to the right. A
loan younger than k at the snapshot therefore carries no modelled default risk for its first
(k - age) months, which understates the 12-month ECL of the youngest cohort. That is a property
of the pre-registered dating rule, not a fitted result.

Run as: python -m ecl.engine run [--k auto|<int>] [--ur-shift PP]
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from . import data as _data
from . import ead as _ead
from . import exits as _exits
from . import experiments as _experiments
from . import fit as _fit
from . import macro as _macro
from . import panel as _panel
from . import publish as _publish

ARM = "A10 engine"
REPORT_PATH = Path("results/ecl.md")
SUMMARY_PATH = Path("results/ecl.json")
LOANS_PATH = "data/raw/accepted_varchar.parquet"

#: Longest contractual term, so the widest remaining-life projection any loan can have. Matches
#: ecl.fit.AGE_CAP for the same reason: nothing past month 60 is a month of a loan's life.
MAX_MONTHS = 60

#: §2.5 stage-3 proxy. "Default" is a status a loan can still carry while on the book; "Charged
#: Off" never appears in the engine's population (those loans have left the book) but is kept
#: here so stage() is total over the statuses the file contains.
STAGE3_STATUSES = frozenset({"Default", "Charged Off"})

#: §2.5's 30-DPD backstop bucket. Grace and Late (16-30 days) are explicitly NOT a backstop hit:
#: they go through the PD rule like everything else.
LATE_31_120 = "Late (31-120 days)"

#: §2.5: stage 3 is Default, or Late 31-120 with >= 4 months since the last payment. The
#: sensitivity the plan names is 3 months.
STAGE3_MONTHS = 4
STAGE3_MONTHS_SENSITIVITY = 3

#: §2.5: "Threshold swept from 1.5x to 4x". Six half-step rungs across that stated range.
PD_RATIO_THRESHOLDS = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0)

#: §2.5 / A21: "a drop of >= X points in last_fico_range_low vs origination. X is swept over
#: 20/40/60."
FICO_DROP_THRESHOLDS = (20, 40, 60)

#: The configuration the headline reserve is quoted at. The plan sweeps and does not name a
#: headline, so one had to be chosen: 2.0x is a doubling of remaining-lifetime PD (the most
#: commonly disclosed SICR trigger) and 40 points is the middle of the registered FICO sweep.
#: Every other rung of both sweeps is reported beside it in results/ecl_staging_sweep.csv.
HEADLINE_PD_THRESHOLD = 2.0
HEADLINE_FICO_THRESHOLD = 40

#: A refreshed FICO below this is LendingClub's "no score available" marker (0 or blank), not a
#: borrower who collapsed to a 200 score.
MIN_VALID_FICO = 300

#: Loans processed per vectorised block. 50k x 60 months x 8 bytes is about 24 MB per working
#: array, which keeps the engine well inside the standing memory rule next to the GPU job.
LOAN_CHUNK = 50_000
PAIR_CHUNK = 50_000

_SICR_MACRO_NOTE = (
    "The §2.5 PD-ratio SICR test compares the loan's remaining-lifetime default probability at "
    "today's unemployment with the same horizon's probability at the unemployment that prevailed "
    "when it was issued. M0 carries no macro term, so the only thing that can move between those "
    "two readings is unemployment, entering the default hazard's logit through the macro ladder's "
    "state-UR coefficient: logit(h_now) = logit(h_M0) + beta_ur * (UR_state(2019-03) - "
    "UR_state(issue month)). The denominator is M0 untouched. Every other input -- grade, term, "
    "vintage, FICO band, age -- is identical on both sides by construction, which is exactly why "
    "an application-data-only spine produces a near-zero SICR signal: it cannot see a borrower "
    "deteriorate. That is the pre-registered null the plan's §5 bullet 2 names, and it is the "
    "reason A21 (refreshed FICO) exists."
)

_G2_NOT_IDENTIFIED_NOTE = (
    "G2's verdict (results/g2.json) is \"not identified\": M3's CR2 confidence interval "
    "covers zero and M5's beta is far outside +/-50% of M3's. The PD-ratio rule is still "
    "evaluated at M3's point estimate, because M3 is the rung §2.4 registers the verdict's "
    "interval on and a staging rule needs one number; the CI bounds are reported beside it as a "
    "range. Running the stress test at those bounds is A12's job (ecl.scenarios), not this engine's."
)

_NO_SCENARIO_NOTE = (
    "This reserve is the base-conditions reserve: realised unemployment to 2019-03, with no "
    "forward macro path and no scenario weighting. The downside-only half of the CIBC-style "
    "disclosure triplet needs the scenario paths A11 builds (ecl.scenarios); `run(ur_shift=...)` is the "
    "hook it plugs into -- it shifts every projected month's default-hazard logit by "
    "beta_ur * ur_shift, so a +2pp downside is one call with ur_shift=2.0."
)


# ---------------------------------------------------------------------------
# the three pure functions the acceptance test pins
# ---------------------------------------------------------------------------

def base_status(status) -> str:
    """The loan status with LendingClub's "does not meet the credit policy" prefix stripped.

    §2.2 excludes the policy loans from the panel, but the prefix is a wrapper around an ordinary
    status, so staging reads the status underneath it rather than treating the whole string as an
    unknown state.
    """
    s = str(status)
    if s.startswith(_exits.POLICY_PREFIX):
        s = s[len(_exits.POLICY_PREFIX):]
    return s.strip()


def stage(status, months_since_last_payment, pd_ratio, pd_threshold,
          stage3_months: int = STAGE3_MONTHS, fico_drop=None, fico_threshold=None) -> int:
    """IFRS 9 stage (1, 2 or 3) for one loan at the snapshot, under plan §2.5.

    - stage 3: Default status, or Late 31-120 with >= `stage3_months` months since the last
      payment (the plan's own sensitivity is stage3_months=3);
    - stage 2 by backstop: the rest of Late 31-120, i.e. the 30-days-past-due backstop;
    - everything else (Current, In Grace Period, Late 16-30) is stage 1 unless a SICR rule fires:
      the PD ratio reaching `pd_threshold`, or -- when both are supplied -- a refreshed-FICO drop
      reaching `fico_threshold` (A21).

    Grace and Late (16-30 days) are deliberately not backstop hits: §2.5 routes them through the
    PD rule like any current loan. Comparisons are ">=" on both SICR rules, so a ratio exactly at
    the threshold stages up; a missing (NaN) ratio or FICO drop simply fails its comparison and
    leaves the loan where the other rules put it.
    """
    base = base_status(status)
    if base in STAGE3_STATUSES:
        return 3
    if base == LATE_31_120:
        msl = months_since_last_payment
        if msl is not None and not pd.isna(msl) and float(msl) >= float(stage3_months):
            return 3
        return 2
    if pd_ratio is not None and pd_threshold is not None and not pd.isna(pd_ratio):
        if float(pd_ratio) >= float(pd_threshold):
            return 2
    if fico_drop is not None and fico_threshold is not None and not pd.isna(fico_drop):
        if float(fico_drop) >= float(fico_threshold):
            return 2
    return 1


def ecl_loan(pd_, lgd, ead, rate_pct, stage: int) -> float:
    """Expected credit loss for one loan, in the loan's own currency units.

    `pd_` is the marginal (competing-risk) probability of defaulting in each month ahead, month 1
    first -- the probability of defaulting in that month and not before, net of prepayment.
    `ead` is either one exposure or one per month ahead. `rate_pct` is the loan's annual interest
    rate in percent; IFRS 9 discounts at the original effective interest rate, so each month j is
    discounted by (1 + rate_pct/1200)^-j.

    - stage 1: the next 12 months only (or the whole remaining life, if it is shorter);
    - stage 2: the full remaining life;
    - stage 3: the loan is already credit-impaired, so the loss is LGD x EAD with no PD and no
      discounting (the exposure is current, not a future month's).
    """
    if stage not in (1, 2, 3):
        raise ValueError(f"stage must be 1, 2 or 3, got {stage!r}")
    lgd = float(lgd)
    ead_arr = np.asarray(ead, dtype=float)
    if stage == 3:
        current = float(ead_arr) if ead_arr.ndim == 0 else float(ead_arr.reshape(-1)[0])
        return lgd * current

    pd_arr = np.asarray(pd_, dtype=float).reshape(-1)
    horizon = min(12, len(pd_arr)) if stage == 1 else len(pd_arr)
    if horizon == 0:
        return 0.0
    r = float(rate_pct) / 1200.0
    months = np.arange(1, horizon + 1, dtype=float)
    discount = (1.0 + r) ** (-months)
    exposure = ead_arr if ead_arr.ndim == 0 else ead_arr.reshape(-1)[:horizon]
    return float(np.sum(pd_arr[:horizon] * lgd * exposure * discount))


def weighted(ecl_by_scenario: dict, weights: dict, tol: float = 1e-9) -> float:
    """Probability-weighted ECL across scenarios (IFRS 9 5.5.17).

    Raises ValueError unless the two mappings cover exactly the same scenarios and the weights
    are non-negative and sum to 1. Both checks are deliberate: a silently renormalised or
    silently dropped scenario is the kind of error that moves a reserve without anyone noticing.
    """
    if set(ecl_by_scenario) != set(weights):
        raise ValueError(
            f"scenario keys differ: ecl has {sorted(ecl_by_scenario)}, weights have "
            f"{sorted(weights)}"
        )
    negative = sorted(k for k, w in weights.items() if w < 0)
    if negative:
        raise ValueError(f"negative scenario weight(s): {negative}")
    total = float(sum(weights.values()))
    if abs(total - 1.0) > tol:
        raise ValueError(f"scenario weights sum to {total}, not 1")
    return float(sum(ecl_by_scenario[k] * weights[k] for k in weights))


# ---------------------------------------------------------------------------
# inputs for the real run
# ---------------------------------------------------------------------------

def _resolve_k(k_arg: str = "auto") -> int:
    if str(k_arg) == "auto":
        p = Path("results/k.json")
        if not p.exists():
            raise SystemExit("results/k.json not found: run ecl.kevidence first")
        return int(json.loads(p.read_text(encoding="utf-8"))["k"])
    return int(k_arg)


def _load_lgd(path: str | Path = "results/lgd_fit.json") -> dict:
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"{p} not found: run `python -m ecl.lgd fit` first")
    return json.loads(p.read_text(encoding="utf-8"))


def _load_beta_ur(path: str | Path = "results/g2.json", rung: str = "M3") -> dict:
    """The macro ladder's state-UR coefficient and its CR2 interval, from the registered rung.

    M3 (state UR + state FE + calendar-quarter FE) is the rung §2.4 hangs the verdict's interval
    on, so it is the one the SICR PD ratio reads. The verdict itself is carried along so the
    report can say "not identified" wherever the ratio is quoted.
    """
    p = Path(path)
    if not p.exists():
        raise SystemExit(f"{p} not found: run `python -m ecl.macro ladder` first")
    g2 = json.loads(p.read_text(encoding="utf-8"))
    match = [r for r in g2["rungs"] if r["model"] == rung]
    if not match:
        raise SystemExit(f"{p} has no rung {rung!r}")
    r = match[0]
    return {
        "rung": rung,
        "beta_ur": float(r["beta_ur"]),
        "ci_lo": float(r["ci_lo"]),
        "ci_hi": float(r["ci_hi"]),
        "verdict": g2.get("verdict"),
        "g2_identified": g2.get("g2_identified"),
    }


def _state_ur_wide(fred_dir=_macro.FRED_DIR) -> pd.DataFrame:
    """state x cal_m -> unemployment rate, as a lookup frame (one row per state-month)."""
    ur = _macro.load_state_ur(fred_dir)
    return ur.rename(columns={"ur": "ur_value"})


# ---------------------------------------------------------------------------
# the population still on the book at the snapshot
# ---------------------------------------------------------------------------

def open_book(loans: pd.DataFrame, k: int, snapshot: int | None = None) -> pd.DataFrame:
    """Every loan still on the balance sheet at the snapshot, with the staging/ECL inputs.

    "On the book" is every loan whose status is neither Charged Off nor Fully Paid -- so Current,
    In Grace Period, both Late buckets and Default -- minus the §2.2 exclusions (IA and the
    "does not meet the credit policy" loans, which `ecl.exits.exit_table` flags) and minus the
    raw file's two non-loan summary rows.

    Note the one place this differs from `exit_table`'s own "censored at the snapshot" set: a
    loan whose status is literally "Default" is dated as a default event by §2.2 (a design choice:
    IFRS 9 treats Default and Charged Off as the same event), yet it is still sitting on the
    balance sheet at 2019-03 and §2.5 names it the stage-3 proxy. Reserving for it is the whole
    point of stage 3, so it is kept in the population here and reported separately.
    """
    if snapshot is None:
        snapshot = _data.SNAPSHOT

    exit_cols = loans[["id", "issue_m", "term", "status", "state", "last_pymnt_m",
                       "settle_flag", "settle_flag_m"]]
    exits = _exits.exit_table(exit_cols, k, snapshot=snapshot)

    base = loans["status"].map(base_status)
    on_book = ~base.isin({"Charged Off", "Fully Paid"})

    # The raw CSV ends with two summary lines ("Total amount funded in policy code 1: ..."), which
    # parse into rows with no id, issue month or term. They are not loans; a missing status would
    # otherwise read as "not closed" and put them on the book.
    usable = loans[["id", "issue_m", "term", "int_rate", "installment",
                    "funded_amnt"]].notna().all(axis=1)

    pop = loans.loc[on_book & usable & ~exits["excluded"].to_numpy()].copy()
    pop["base_status"] = base.loc[pop.index]
    pop["age"] = (snapshot - pop["issue_m"]).astype("int64")
    pop["vintage"] = (pop["issue_m"] // 12).astype("int64")
    pop["term"] = pop["term"].astype("int64")
    pop["fico_band"] = _panel.fico_band(pop["fico_range_low"]).fillna("unknown")
    pop["horizon"] = np.clip(pop["term"] - pop["age"], 0, MAX_MONTHS).astype("int64")

    # Months since the last payment, for the §2.5 stage-3 proxy. A loan that has never paid has
    # no last-payment month; its age is then the honest count of months without a payment.
    msl = (snapshot - pop["last_pymnt_m"]).astype("float64")
    pop["months_since_last_payment"] = msl.fillna(pop["age"].astype("float64"))

    # A21: the refreshed-FICO drop against origination. last_fico_range_low is a post-origination
    # field (it is on ecl.data's leak denylist, correctly, for the hazard models) -- it is used
    # here as a staging *observable at the snapshot*, never as a model feature, which is exactly
    # the distinction §2.5 draws when it says "valid at the snapshot only".
    refreshed = pop["last_fico_range_low"].astype("float64")
    refreshed = refreshed.where(refreshed >= MIN_VALID_FICO)
    pop["last_fico"] = refreshed
    pop["fico_drop"] = pop["fico_range_low"].astype("float64") - refreshed

    return pop.reset_index(drop=True)


# ---------------------------------------------------------------------------
# hazard curves, per origination profile x current age
# ---------------------------------------------------------------------------

PROFILE_COLUMNS = ["grade", "term", "vintage", "fico_band", "age"]


def _profiles(pop: pd.DataFrame) -> pd.DataFrame:
    prof = pop[PROFILE_COLUMNS].drop_duplicates().reset_index(drop=True)
    prof["horizon"] = np.clip(prof["term"] - prof["age"], 0, MAX_MONTHS).astype("int64")
    prof["profile_id"] = np.arange(len(prof), dtype=np.int64)
    return prof


def profile_hazards(model, prof: pd.DataFrame):
    """(h_default, h_prepay) as (n_profiles, MAX_MONTHS) arrays, zero-padded past each profile's
    remaining term.

    One `predict_hazards` call for every (profile, month ahead) the population needs. Month j of
    profile p is the loan at age `age_p + j`, so the structural zeros ecl.fit applies (no default
    below age k, no prepay in the contract's last 3 months) land on exactly the right months.
    Padding with zero hazards past the horizon is what makes the downstream recursion treat those
    months as "the contract has ended": retention stays 1 and no further loss accrues.
    """
    horizons = prof["horizon"].to_numpy(dtype=np.int64)
    total = int(horizons.sum())
    n_prof = len(prof)
    h_default = np.zeros((n_prof, MAX_MONTHS))
    h_prepay = np.zeros((n_prof, MAX_MONTHS))
    if total == 0:
        return h_default, h_prepay

    row = np.repeat(np.arange(n_prof, dtype=np.int64), horizons)
    starts = np.concatenate(([0], np.cumsum(horizons)))[:-1]
    month_ahead = np.arange(total, dtype=np.int64) - np.repeat(starts, horizons) + 1

    frame = pd.DataFrame({
        "age": prof["age"].to_numpy()[row] + month_ahead,
        "grade": prof["grade"].to_numpy()[row],
        "term": prof["term"].to_numpy()[row],
        "vintage": prof["vintage"].to_numpy()[row],
        "fico_band": prof["fico_band"].to_numpy()[row],
    })
    hd, hp = model.predict_hazards(frame)
    h_default[row, month_ahead - 1] = hd
    h_prepay[row, month_ahead - 1] = hp
    return h_default, h_prepay


def marginal_default(h_default: np.ndarray, h_prepay: np.ndarray) -> np.ndarray:
    """Competing-risk marginal default probability per month, row-wise.

    The same recursion as ecl.hazard.cumulative_incidence, run on a whole matrix of curves at
    once: marginal_j = (prod_{i<j} (1 - h_default_i - h_prepay_i)) * h_default_j.
    """
    retention = np.clip(1.0 - h_default - h_prepay, 0.0, 1.0)
    surv = np.cumprod(retention, axis=1)
    surv_prior = np.concatenate(
        [np.ones((len(retention), 1)), surv[:, :-1]], axis=1
    )
    return surv_prior * h_default


def _shift_default_hazard(h_default: np.ndarray, delta_logit) -> np.ndarray:
    """h_default with `delta_logit` added to its logit, leaving structural zeros at zero.

    A hazard of exactly 0 is §2.2 saying the exit is impossible in that month (default below age
    k, or past the contract's end). logit(0) is -inf and expit(-inf + anything) is 0, so the
    identity is already the mathematically right answer -- it is written out explicitly only
    because logit(0) would otherwise raise a numpy warning on every call.
    """
    alive = h_default > 0.0
    out = np.zeros_like(h_default)
    if not alive.any():
        return out
    shifted = logit(np.clip(h_default, 1e-15, 1.0 - 1e-15)) + delta_logit
    out[alive] = expit(shifted[alive])
    return out


# ---------------------------------------------------------------------------
# the §2.5 PD-ratio SICR test
# ---------------------------------------------------------------------------

def pd_ratio_table(pop: pd.DataFrame, prof: pd.DataFrame, h_default: np.ndarray,
                   h_prepay: np.ndarray, beta_ur: float, ur: pd.DataFrame,
                   snapshot: int | None = None) -> pd.DataFrame:
    """One PD ratio per (profile, state) pair present in the population (see _SICR_MACRO_NOTE).

    The pair key is (profile, state) and nothing more because the profile already pins the issue
    month: age = snapshot - issue_m, so a profile's age *is* its issue month, and the UR change a
    loan has lived through is a function of its state and its age alone.
    """
    if snapshot is None:
        snapshot = _data.SNAPSHOT

    pairs = pop[["profile_id", "state", "age"]].drop_duplicates().reset_index(drop=True)
    now = ur[ur["cal_m"] == snapshot][["state", "ur_value"]].rename(
        columns={"ur_value": "ur_now"})
    issue = ur.rename(columns={"cal_m": "issue_cal_m", "ur_value": "ur_issue"})
    pairs["issue_cal_m"] = snapshot - pairs["age"]
    pairs = pairs.merge(now, on="state", how="left")
    pairs = pairs.merge(issue, on=["state", "issue_cal_m"], how="left")
    pairs["ur_delta"] = pairs["ur_now"] - pairs["ur_issue"]
    pairs["ur_missing"] = pairs["ur_delta"].isna()
    pairs["ur_delta"] = pairs["ur_delta"].fillna(0.0)

    pid = pairs["profile_id"].to_numpy()
    delta = pairs["ur_delta"].to_numpy(dtype=float)
    cif_base = np.zeros(len(pairs))
    cif_now = np.zeros(len(pairs))
    for s in range(0, len(pairs), PAIR_CHUNK):
        sl = slice(s, min(s + PAIR_CHUNK, len(pairs)))
        hd = h_default[pid[sl]]
        hp = h_prepay[pid[sl]]
        cif_base[sl] = marginal_default(hd, hp).sum(axis=1)
        hd_now = _shift_default_hazard(hd, beta_ur * delta[sl][:, None])
        cif_now[sl] = marginal_default(hd_now, hp).sum(axis=1)

    pairs["pd_lifetime_at_issue_conditions"] = cif_base
    pairs["pd_lifetime_now"] = cif_now
    # A profile with no remaining term (a loan past its contractual maturity still flagged open)
    # has zero lifetime PD on both sides. The ratio is 1 there -- "no change in credit risk" --
    # rather than 0/0: there is no risk to have increased.
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(cif_base > 0, cif_now / cif_base, 1.0)
    pairs["pd_ratio"] = ratio
    return pairs.drop(columns=["age", "issue_cal_m"])


# ---------------------------------------------------------------------------
# per-loan ECL
# ---------------------------------------------------------------------------

def loan_ecl(pop: pd.DataFrame, pd_matrix: np.ndarray, k: int, lgd: float,
             chunk: int = LOAN_CHUNK):
    """(ecl_12m, ecl_lifetime, ead_now) per loan, as arrays aligned with `pop`.

    Vectorised over months ahead rather than looping `ecl_loan` 1.17M times. The two paths are
    pinned against each other in tests/test_engine_unit.py (a random sample of real-shaped loans
    is run through both and asserted equal), so the scalar function stays the definition and this
    is only its block form.

    EAD follows §2.6: a default booked at loan age a is dated k months after the borrower
    actually stopped paying, so the exposure is the scheduled balance at age a - k plus k months
    of accrued interest on it. `ead_now` is the same quantity evaluated at today's age -- the
    exposure a stage-3 loan is already carrying.
    """
    n = len(pop)
    months = np.arange(1, MAX_MONTHS + 1, dtype=float)
    funded = pop["funded_amnt"].to_numpy(dtype=float)
    rate = pop["int_rate"].to_numpy(dtype=float)
    inst = pop["installment"].to_numpy(dtype=float)
    age = pop["age"].to_numpy(dtype=float)
    pid = pop["profile_id"].to_numpy()

    e12 = np.zeros(n)
    elt = np.zeros(n)
    for s in range(0, n, chunk):
        sl = slice(s, min(s + chunk, n))
        r = (rate[sl] / 1200.0)[:, None]
        t = age[sl][:, None] + months[None, :] - k
        balance = _ead.scheduled_balance(funded[sl][:, None], rate[sl][:, None],
                                         inst[sl][:, None], t)
        exposure = balance * (1.0 + r * k)
        discount = (1.0 + r) ** (-months[None, :])
        contrib = pd_matrix[pid[sl]] * exposure * discount
        elt[sl] = lgd * contrib.sum(axis=1)
        e12[sl] = lgd * contrib[:, :12].sum(axis=1)

    ead_now = np.asarray(_ead.ead(funded, rate, inst, age, k), dtype=float)
    return e12, elt, ead_now


# ---------------------------------------------------------------------------
# staging and the reserve
# ---------------------------------------------------------------------------

def stage_vector(pop: pd.DataFrame, pd_threshold: float | None,
                 fico_threshold: float | None,
                 stage3_months: int = STAGE3_MONTHS) -> np.ndarray:
    """§2.5 staging for the whole population at one threshold configuration.

    The block form of `stage()`; tests/test_engine_unit.py asserts the two agree row by row.
    Either threshold may be None to switch that SICR rule off, which is how the PD-only and
    FICO-only arms of the sweep are built.
    """
    base = pop["base_status"].to_numpy()
    msl = pop["months_since_last_payment"].to_numpy(dtype=float)
    st = np.ones(len(pop), dtype=np.int64)

    late = base == LATE_31_120
    st[late] = 2
    st[late & (msl >= float(stage3_months))] = 3
    st[np.isin(base, sorted(STAGE3_STATUSES))] = 3

    performing = (st == 1)
    sicr = np.zeros(len(pop), dtype=bool)
    if pd_threshold is not None:
        ratio = pop["pd_ratio"].to_numpy(dtype=float)
        sicr |= np.nan_to_num(ratio, nan=-np.inf) >= float(pd_threshold)
    if fico_threshold is not None:
        drop = pop["fico_drop"].to_numpy(dtype=float)
        sicr |= np.nan_to_num(drop, nan=-np.inf) >= float(fico_threshold)
    st[performing & sicr] = 2
    return st


@dataclass
class Reserve:
    """One staging configuration's reserve, and the pieces it is built from."""
    pd_threshold: float | None
    fico_threshold: float | None
    stage3_months: int
    n_stage1: int
    n_stage2: int
    n_stage3: int
    n_stage2_backstop: int
    n_stage2_pd_rule: int
    n_stage2_fico_rule: int
    reserve_usd: float
    reserve_no_stage2_usd: float
    sicr_share_of_reserve: float
    ecl_per_1000_lent: float


def reserve_at(pop: pd.DataFrame, e12: np.ndarray, elt: np.ndarray, stage3_ecl: np.ndarray,
               pd_threshold: float | None, fico_threshold: float | None,
               stage3_months: int = STAGE3_MONTHS) -> Reserve:
    """The IFRS 9 reserve under one staging configuration, plus the CIBC-style counterfactual.

    `reserve_no_stage2_usd` is "the reserve if no performing loan were stage 2": every loan that
    is not credit-impaired carries 12-month ECL. That is the disclosure CIBC publishes, and the
    gap between it and the real reserve is what `sicr_share_of_reserve` measures -- the share of
    the reserve that exists only because of the "has credit risk increased significantly?"
    judgement call.
    """
    st = stage_vector(pop, pd_threshold, fico_threshold, stage3_months)
    is3 = st == 3
    is2 = st == 2
    is1 = st == 1

    reserve = float(stage3_ecl[is3].sum() + elt[is2].sum() + e12[is1].sum())
    no_stage2 = float(stage3_ecl[is3].sum() + e12[~is3].sum())
    share = (reserve - no_stage2) / reserve if reserve > 0 else float("nan")
    funded_total = float(pop["funded_amnt"].sum())

    base = pop["base_status"].to_numpy()
    backstop = is2 & (base == LATE_31_120)
    by_pd = np.zeros(len(pop), dtype=bool)
    by_fico = np.zeros(len(pop), dtype=bool)
    if pd_threshold is not None:
        by_pd = is2 & ~backstop & (
            np.nan_to_num(pop["pd_ratio"].to_numpy(dtype=float), nan=-np.inf)
            >= float(pd_threshold)
        )
    if fico_threshold is not None:
        by_fico = is2 & ~backstop & (
            np.nan_to_num(pop["fico_drop"].to_numpy(dtype=float), nan=-np.inf)
            >= float(fico_threshold)
        )

    return Reserve(
        pd_threshold=pd_threshold, fico_threshold=fico_threshold, stage3_months=stage3_months,
        n_stage1=int(is1.sum()), n_stage2=int(is2.sum()), n_stage3=int(is3.sum()),
        n_stage2_backstop=int(backstop.sum()), n_stage2_pd_rule=int(by_pd.sum()),
        n_stage2_fico_rule=int(by_fico.sum()),
        reserve_usd=reserve, reserve_no_stage2_usd=no_stage2, sicr_share_of_reserve=share,
        ecl_per_1000_lent=(1000.0 * reserve / funded_total) if funded_total > 0 else float("nan"),
    )


def _sweep_frame(rows: list[Reserve], n_loans: int) -> pd.DataFrame:
    out = pd.DataFrame([{
        "pd_threshold": "off" if r.pd_threshold is None else f"{r.pd_threshold:g}x",
        "fico_threshold": "off" if r.fico_threshold is None else f"{r.fico_threshold:g}",
        "stage3_months": r.stage3_months,
        "n_loans": n_loans,
        "n_stage1": r.n_stage1, "n_stage2": r.n_stage2, "n_stage3": r.n_stage3,
        "n_stage2_backstop": r.n_stage2_backstop,
        "n_stage2_pd_rule": r.n_stage2_pd_rule,
        "n_stage2_fico_rule": r.n_stage2_fico_rule,
        "stage2_share_pct": 100.0 * r.n_stage2 / n_loans if n_loans else float("nan"),
        "reserve_usd": r.reserve_usd,
        "reserve_no_stage2_usd": r.reserve_no_stage2_usd,
        "sicr_share_of_reserve": r.sicr_share_of_reserve,
        "ecl_per_1000_lent": r.ecl_per_1000_lent,
    } for r in rows])
    return out


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------

def run(k_arg: str = "auto", loans_path: str = LOANS_PATH, out_dir: str = "results",
        ur_shift: float = 0.0, log: bool = True, model_path: str | Path | None = None,
        report_path: str | Path | None = None, summary_path: str | Path | None = None,
        arm: str = ARM, min_cell: int = _publish.MIN_CELL, pd_arm_prefix: str = "A10",
        fico_arm_prefix: str = "A21", stage3_arm: str = "A10 stage3 sensitivity 3m") -> dict:
    """Stage and reserve every loan on the book at 2019-03, sweep both SICR thresholds, and
    write results/ecl_*.csv, results/ecl.md and results/ecl.json.

    `ur_shift` adds a flat shift (in percentage points of unemployment) to every projected
    month's default-hazard logit through beta_ur. It is 0 for the registered base-conditions run;
    A11/A12 (ecl.scenarios) use it to price a scenario path without reopening this module.

    `model_path`/`report_path`/`summary_path`/`arm`/`min_cell` exist for the v2 pipeline
    (ecl.v2), which refits M0 on a differently-dated panel (the "censor" default_after_snapshot
    mode) and must never read or write a v1 file; every default reproduces the registered v1
    call exactly.
    """
    k = _resolve_k(k_arg)
    report_path = Path(report_path) if report_path is not None else REPORT_PATH
    summary_path = Path(summary_path) if summary_path is not None else SUMMARY_PATH
    snapshot = _data.SNAPSHOT
    lgd_fit = _load_lgd()
    lgd = float(lgd_fit["lgd_mixture"])
    macro = _load_beta_ur()
    beta_ur = macro["beta_ur"]

    print(f"k={k}, LGD={lgd:.4f} (mixture, results/lgd_fit.json), "
          f"beta_ur={beta_ur:+.5f} ({macro['rung']}, verdict '{macro['verdict']}')")

    loans = _data.load_loans(loans_path)
    pop = open_book(loans, k, snapshot)
    del loans
    n_loans = len(pop)
    print(f"{n_loans:,} loans on the book at {_data.month_label(snapshot)}")
    status_mix = pop["base_status"].value_counts().to_dict()
    print(f"  status mix: {status_mix}")
    n_past_maturity = int((pop["horizon"] == 0).sum())
    n_no_refreshed_fico = int(pop["last_fico"].isna().sum())

    prof = _profiles(pop)
    pop = pop.merge(prof[PROFILE_COLUMNS + ["profile_id"]], on=PROFILE_COLUMNS, how="left")
    print(f"  {len(prof):,} distinct (grade, term, vintage, fico_band, age) profiles")

    h_default, h_prepay = profile_hazards(_fit.load_m0(model_path), prof)
    if ur_shift:
        h_default = _shift_default_hazard(h_default, beta_ur * float(ur_shift))
    pd_matrix = marginal_default(h_default, h_prepay)

    ur = _state_ur_wide()
    pairs = pd_ratio_table(pop, prof, h_default, h_prepay, beta_ur, ur, snapshot)
    n_ur_missing = int(pairs["ur_missing"].sum())
    pop = pop.merge(
        pairs[["profile_id", "state", "pd_ratio", "ur_delta",
               "pd_lifetime_now", "pd_lifetime_at_issue_conditions"]],
        on=["profile_id", "state"], how="left",
    )

    e12, elt, ead_now = loan_ecl(pop, pd_matrix, k, lgd)
    stage3_ecl = lgd * ead_now

    # O2's two bounds, measured on the performing book only (stage-3 loans carry LGD x EAD under
    # either horizon, so including them would dilute the very ratio bullet 2 quotes). The
    # all-loans variant is in results/ecl.json for anyone who wants it.
    st_headline = stage_vector(pop, HEADLINE_PD_THRESHOLD, HEADLINE_FICO_THRESHOLD)
    performing = st_headline != 3
    ecl_12m_usd = float(e12[performing].sum())
    ecl_lifetime_usd = float(elt[performing].sum())
    ratio_lt_12m = ecl_lifetime_usd / ecl_12m_usd if ecl_12m_usd > 0 else float("nan")
    print(f"  performing book: 12-month ECL ${ecl_12m_usd:,.0f}, lifetime ${ecl_lifetime_usd:,.0f} "
          f"({ratio_lt_12m:.2f}x)")

    # --- the sweeps -------------------------------------------------------
    pd_only = [reserve_at(pop, e12, elt, stage3_ecl, t, None) for t in PD_RATIO_THRESHOLDS]
    fico_only = [reserve_at(pop, e12, elt, stage3_ecl, None, x) for x in FICO_DROP_THRESHOLDS]
    combined = [
        reserve_at(pop, e12, elt, stage3_ecl, t, x)
        for t in PD_RATIO_THRESHOLDS for x in FICO_DROP_THRESHOLDS
    ]
    neither = reserve_at(pop, e12, elt, stage3_ecl, None, None)
    headline = reserve_at(pop, e12, elt, stage3_ecl,
                          HEADLINE_PD_THRESHOLD, HEADLINE_FICO_THRESHOLD)
    stage3_sens = reserve_at(pop, e12, elt, stage3_ecl, HEADLINE_PD_THRESHOLD,
                             HEADLINE_FICO_THRESHOLD, STAGE3_MONTHS_SENSITIVITY)

    sweep = _sweep_frame([neither] + pd_only + fico_only + combined + [stage3_sens], n_loans)
    _publish.check_table(sweep, min_cell=min_cell)

    # --- by-grade view ----------------------------------------------------
    by_grade = _by_grade(pop, e12, elt, stage3_ecl, st_headline, min_cell=min_cell)
    _publish.check_table(by_grade, min_cell=min_cell)

    stage_mix = _stage_mix(pop, e12, elt, stage3_ecl, st_headline)
    _publish.check_table(stage_mix, min_cell=min_cell)

    # --- CI-bounds sensitivity on the PD-ratio rule ------------------------
    ci_rows = []
    for label, beta in (("ci_lo", macro["ci_lo"]), ("point", beta_ur), ("ci_hi", macro["ci_hi"])):
        alt = _pd_ratio_at_beta(pop, pairs, h_default, h_prepay, beta)
        alt_pop = pop.assign(pd_ratio=alt)
        r = reserve_at(alt_pop, e12, elt, stage3_ecl, HEADLINE_PD_THRESHOLD, None)
        ci_rows.append({
            "beta_ur_source": label, "beta_ur": beta, "n_loans": n_loans,
            "max_pd_ratio": float(np.nanmax(alt)),
            "n_stage2_pd_rule": r.n_stage2_pd_rule,
            "reserve_usd": r.reserve_usd,
            "sicr_share_of_reserve": r.sicr_share_of_reserve,
        })
    ci_table = pd.DataFrame(ci_rows)
    _publish.check_table(ci_table, min_cell=min_cell)

    # --- why the PD-ratio rule fires where it does --------------------------
    # A logit shift of beta_ur * d multiplies the default odds by exp(beta_ur * d), and at
    # hazards of a few tenths of a percent a month the odds ratio and the lifetime-PD ratio agree
    # to well under a percent, so the unemployment rise a threshold needs is about
    # log(threshold) / beta_ur. Stated as an approximation, beside the rise the book actually
    # lived through, because it is the clearest way to see whether the rule can bind at all.
    null_table = pd.DataFrame({
        "pd_threshold": [f"{t:g}x" for t in PD_RATIO_THRESHOLDS],
        "n_loans": n_loans,
        "ur_rise_needed_pp": [float(np.log(t) / beta_ur) for t in PD_RATIO_THRESHOLDS],
        "n_loans_triggered": [r.n_stage2_pd_rule for r in pd_only],
    })
    _publish.check_table(null_table, min_cell=min_cell)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sweep.to_csv(out / "ecl_staging_sweep.csv", index=False)
    by_grade.to_csv(out / "ecl_by_grade.csv", index=False)
    stage_mix.to_csv(out / "ecl_stage_mix.csv", index=False)
    ci_table.to_csv(out / "ecl_sicr_macro_bounds.csv", index=False)
    null_table.to_csv(out / "ecl_pd_ratio_null.csv", index=False)

    summary = {
        "k": k,
        "snapshot": _data.month_label(snapshot),
        "ur_shift_pp": float(ur_shift),
        "lgd_mixture": lgd,
        "beta_ur": macro,
        "n_loans_on_book": n_loans,
        "funded_amnt_usd": float(pop["funded_amnt"].sum()),
        "status_mix": {str(kk): int(vv) for kk, vv in status_mix.items()},
        "n_past_contractual_maturity": n_past_maturity,
        "n_without_refreshed_fico": n_no_refreshed_fico,
        "n_profile_state_pairs_without_ur": n_ur_missing,
        "n_profiles": int(len(prof)),
        "ecl_12m_usd_performing": ecl_12m_usd,
        "ecl_lifetime_usd_performing": ecl_lifetime_usd,
        "ecl_lifetime_over_12m": ratio_lt_12m,
        "ecl_12m_usd_all_loans": float(e12.sum() + stage3_ecl[~performing].sum()),
        "ecl_lifetime_usd_all_loans": float(elt.sum() + stage3_ecl[~performing].sum()),
        "stage3_ecl_usd": float(stage3_ecl[~performing].sum()),
        "headline": {
            "pd_threshold": HEADLINE_PD_THRESHOLD,
            "fico_threshold": HEADLINE_FICO_THRESHOLD,
            "stage3_months": STAGE3_MONTHS,
            "reserve_usd": headline.reserve_usd,
            "reserve_no_stage2_usd": headline.reserve_no_stage2_usd,
            "sicr_share_of_reserve": headline.sicr_share_of_reserve,
            "ecl_per_1000_lent": headline.ecl_per_1000_lent,
            "n_stage1": headline.n_stage1, "n_stage2": headline.n_stage2,
            "n_stage3": headline.n_stage3,
            "n_stage2_backstop": headline.n_stage2_backstop,
            "n_stage2_pd_rule": headline.n_stage2_pd_rule,
            "n_stage2_fico_rule": headline.n_stage2_fico_rule,
        },
        "stage3_months_sensitivity": {
            "stage3_months": STAGE3_MONTHS_SENSITIVITY,
            "reserve_usd": stage3_sens.reserve_usd,
            "n_stage3": stage3_sens.n_stage3,
            "sicr_share_of_reserve": stage3_sens.sicr_share_of_reserve,
        },
        "pd_ratio_percentiles": {
            str(q): float(np.nanpercentile(pop["pd_ratio"], q))
            for q in (50, 90, 99, 99.9, 100)
        },
        "n_loans_triggered_by_pd_rule": {
            f"{r.pd_threshold:g}x": r.n_stage2_pd_rule for r in pd_only
        },
        "ur_change_since_issue_pp": {
            "min": float(pop["ur_delta"].min()),
            "p50": float(pop["ur_delta"].median()),
            "max": float(pop["ur_delta"].max()),
        },
        "ur_rise_needed_for_pd_threshold_pp": {
            f"{t:g}x": float(np.log(t) / beta_ur) for t in PD_RATIO_THRESHOLDS
        },
        "fico_drop_percentiles": {
            str(q): float(np.nanpercentile(pop["fico_drop"], q))
            for q in (50, 90, 99, 99.9, 100)
        },
        "sicr_macro_note": _SICR_MACRO_NOTE,
        "g2_note": _G2_NOT_IDENTIFIED_NOTE,
        "scenario_note": _NO_SCENARIO_NOTE,
        "fitted_on": date.today().isoformat(),
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _write_report(summary, sweep, by_grade, stage_mix, ci_table, null_table, report_path=report_path)

    if log:
        _log(summary, pd_only, fico_only, headline, stage3_sens, arm=arm,
             pd_arm_prefix=pd_arm_prefix, fico_arm_prefix=fico_arm_prefix, stage3_arm=stage3_arm)
    return summary


def _pd_ratio_at_beta(pop: pd.DataFrame, pairs: pd.DataFrame, h_default: np.ndarray,
                      h_prepay: np.ndarray, beta: float) -> np.ndarray:
    """The per-loan PD ratio recomputed at a different UR coefficient (the G2 CI bounds)."""
    pid = pairs["profile_id"].to_numpy()
    delta = pairs["ur_delta"].to_numpy(dtype=float)
    ratio = np.ones(len(pairs))
    for s in range(0, len(pairs), PAIR_CHUNK):
        sl = slice(s, min(s + PAIR_CHUNK, len(pairs)))
        hd = h_default[pid[sl]]
        hp = h_prepay[pid[sl]]
        base = marginal_default(hd, hp).sum(axis=1)
        now = marginal_default(
            _shift_default_hazard(hd, beta * delta[sl][:, None]), hp
        ).sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio[sl] = np.where(base > 0, now / base, 1.0)
    lookup = pairs[["profile_id", "state"]].copy()
    lookup["r"] = ratio
    merged = pop[["profile_id", "state"]].merge(lookup, on=["profile_id", "state"], how="left")
    return merged["r"].to_numpy(dtype=float)


def _by_grade(pop, e12, elt, stage3_ecl, st, min_cell: int = _publish.MIN_CELL) -> pd.DataFrame:
    df = pd.DataFrame({
        "grade": pop["grade"].to_numpy(),
        "funded_amnt": pop["funded_amnt"].to_numpy(dtype=float),
        "ecl_12m": e12,
        "ecl_lifetime": elt,
        "reserve": np.where(st == 3, stage3_ecl, np.where(st == 2, elt, e12)),
        "is_stage2": (st == 2).astype(float),
        "is_stage3": (st == 3).astype(float),
    })
    g = df.groupby("grade", as_index=False).agg(
        n_loans=("grade", "size"),
        funded_amnt_usd=("funded_amnt", "sum"),
        ecl_12m_usd=("ecl_12m", "sum"),
        ecl_lifetime_usd=("ecl_lifetime", "sum"),
        reserve_usd=("reserve", "sum"),
        n_stage2=("is_stage2", "sum"),
        n_stage3=("is_stage3", "sum"),
    )
    g["n_stage2"] = g["n_stage2"].astype("int64")
    g["n_stage3"] = g["n_stage3"].astype("int64")
    g["ecl_lifetime_over_12m"] = g["ecl_lifetime_usd"] / g["ecl_12m_usd"]
    g["ecl_per_1000_lent"] = 1000.0 * g["reserve_usd"] / g["funded_amnt_usd"]
    g["stage2_share_pct"] = 100.0 * g["n_stage2"] / g["n_loans"]
    return _mask_small_counts(g, ["n_stage2", "n_stage3"], min_cell=min_cell)


def _mask_small_counts(df: pd.DataFrame, columns: list[str],
                        min_cell: int = _publish.MIN_CELL) -> pd.DataFrame:
    """Replace a non-zero count below the publish floor with "<100".

    `ecl.publish.check_table` enforces the floor on the table's own `n_loans` column, but the
    project's rule is that *no* published cell may be built from under 100 loans, and a
    (grade, stage) count is such a cell. Grade G has 48 stage-3 loans, which is the only cell in
    these tables the floor actually binds on; masking it keeps the row rather than dropping a
    whole grade (the k-evidence report drops sub-floor cohorts, but there a whole cohort was below the
    floor, not one column of it). Zero is left as zero: it describes no loan at all. `min_cell`
    exists for the v2 smoke test, which deliberately runs on a tiny --limit sample.
    """
    out = df.copy()
    for col in columns:
        out[col] = [
            f"<{min_cell}" if 0 < int(v) < min_cell else int(v)
            for v in out[col]
        ]
    return out


def _stage_mix(pop, e12, elt, stage3_ecl, st) -> pd.DataFrame:
    reserve = np.where(st == 3, stage3_ecl, np.where(st == 2, elt, e12))
    df = pd.DataFrame({
        "stage": st,
        "funded_amnt": pop["funded_amnt"].to_numpy(dtype=float),
        "reserve": reserve,
    })
    g = df.groupby("stage", as_index=False).agg(
        n_loans=("stage", "size"),
        funded_amnt_usd=("funded_amnt", "sum"),
        reserve_usd=("reserve", "sum"),
    )
    total = g["reserve_usd"].sum()
    g["share_of_reserve_pct"] = 100.0 * g["reserve_usd"] / total if total else float("nan")
    g["coverage_pct_of_funded"] = 100.0 * g["reserve_usd"] / g["funded_amnt_usd"]
    return g


def _cell(value, floats: int) -> str:
    """One markdown cell. Money and counts get thousands separators; everything else the
    requested number of decimals. Built by hand because `DataFrame.to_markdown` needs
    `tabulate`, which is not on this project's approved dependency list."""
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "n/a"
        if abs(value) >= 1000:
            return f"{value:,.0f}"
        return f"{value:.{floats}f}"
    return str(value)


def _md(df: pd.DataFrame, floats: int = 4) -> str:
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    rule = "|" + "---|" * len(df.columns)
    rows = [
        "| " + " | ".join(_cell(v, floats) for v in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, rule] + rows)


def _write_report(summary: dict, sweep, by_grade, stage_mix, ci_table, null_table,
                   report_path: Path = REPORT_PATH) -> None:
    h = summary["headline"]
    urd = summary["ur_change_since_issue_pp"]
    lines = [
        "# A10: the ECL engine, staging (§2.5) and the SICR sweeps",
        "",
        f"Snapshot {summary['snapshot']}; k = {summary['k']}; "
        f"LGD = {summary['lgd_mixture']:.4f} (the §2.6 regime mixture, results/lgd_fit.json); "
        f"discounting at each loan's own contractual rate.",
        "",
        "**Illustrative, not a bookable reserve. US unsecured consumer loans "
        "(LendingClub, issued 2007-2018, snapshot March 2019). Aggregates only; no published "
        "cell under 100 loans.**",
        "",
        "## The book",
        "",
        f"- {summary['n_loans_on_book']:,} loans still on the balance sheet at "
        f"{summary['snapshot']}, ${summary['funded_amnt_usd']:,.0f} originally lent.",
        f"- Status mix: {summary['status_mix']}.",
        f"- {summary['n_past_contractual_maturity']:,} are past their contractual maturity and "
        f"still flagged open: they have no remaining contractual months, so they carry zero "
        f"modelled PD and reserve nothing unless they are stage 3.",
        f"- {summary['n_without_refreshed_fico']:,} carry no usable refreshed FICO "
        f"(last_fico_range_low missing or below {MIN_VALID_FICO}); the A21 rule cannot fire for "
        f"them and they are left in stage 1 by that rule rather than assumed to have "
        f"deteriorated.",
        f"- {summary['n_profiles']:,} distinct (grade, term, vintage, FICO band, age) profiles "
        f"carry the hazard curves.",
        "- This is a narrower set than the 1,170,134 ids the 2020 data profile called \"open at "
        "2019-03\": that count is every loan whose §2.2 exit type is `censored`, which also "
        "includes loans that reached maturity and paid off normally (a matured payoff is "
        "censored, not a prepayment event). Only the loans above are actually on the balance "
        "sheet at the snapshot and need a reserve.",
        "",
        "## O2: 12-month versus lifetime",
        "",
        f"On the performing book (everything not credit-impaired at the headline staging), the "
        f"12-month expected credit loss is **${summary['ecl_12m_usd_performing']:,.0f}** and the "
        f"lifetime expected credit loss is **${summary['ecl_lifetime_usd_performing']:,.0f}**: a "
        f"ratio of **{summary['ecl_lifetime_over_12m']:.2f}x**. Stage-3 loans are excluded from "
        f"both sides because their loss is LGD x EAD under either horizon and would dilute the "
        f"ratio; their ${summary['stage3_ecl_usd']:,.0f} is reported separately.",
        "",
        "## The reserve, the way a bank discloses it",
        "",
        f"| Disclosure | Value |",
        f"|---|---|",
        f"| Reserve as staged (PD ratio >= {h['pd_threshold']}x, refreshed-FICO drop >= "
        f"{h['fico_threshold']} points, stage 3 at {h['stage3_months']}+ months) | "
        f"${h['reserve_usd']:,.0f} |",
        f"| Reserve if no performing loan were stage 2 (all 12-month) | "
        f"${h['reserve_no_stage2_usd']:,.0f} |",
        f"| Share of the reserve that exists only because of the SICR judgement | "
        f"{100 * h['sicr_share_of_reserve']:.2f}% |",
        f"| Reserve per $1,000 originally lent | ${h['ecl_per_1000_lent']:.2f} |",
        f"| Base-conditions / downside-conditions pair | base only (see below) |",
        "",
        _NO_SCENARIO_NOTE,
        "",
        f"Stage mix at the headline configuration: {h['n_stage1']:,} stage 1, "
        f"{h['n_stage2']:,} stage 2 ({h['n_stage2_backstop']:,} by the 30-DPD backstop, "
        f"{h['n_stage2_pd_rule']:,} by the PD-ratio rule, {h['n_stage2_fico_rule']:,} by the "
        f"refreshed-FICO rule; a loan can satisfy more than one), {h['n_stage3']:,} stage 3.",
        "",
        _md(stage_mix, 2),
        "",
        "## §2.5 stage-3 sensitivity",
        "",
        f"Moving the stage-3 proxy from {STAGE3_MONTHS} months since the last payment to "
        f"{summary['stage3_months_sensitivity']['stage3_months']} (the sensitivity the plan "
        f"names) takes stage 3 from {h['n_stage3']:,} to "
        f"{summary['stage3_months_sensitivity']['n_stage3']:,} loans and the reserve from "
        f"${h['reserve_usd']:,.0f} to "
        f"${summary['stage3_months_sensitivity']['reserve_usd']:,.0f}.",
        "",
        "## The PD-ratio SICR rule (§2.5), swept 1.5x to 4x",
        "",
        _SICR_MACRO_NOTE,
        "",
        _G2_NOT_IDENTIFIED_NOTE,
        "",
        f"Observed PD ratios across the book: median "
        f"{summary['pd_ratio_percentiles']['50']:.3f}, 99th percentile "
        f"{summary['pd_ratio_percentiles']['99']:.3f}, maximum "
        f"{summary['pd_ratio_percentiles']['100']:.3f}. Unemployment fell in almost every state "
        f"between issue and 2019-03, so for most loans the ratio is **below** 1: on the "
        f"pre-registered rule they have become *less* risky than at origination, which is what "
        f"the macro data says.",
        "",
        f"**Summed over every threshold the plan sweeps, 1.5x to 4x, the PD-ratio rule stages up "
        f"{sum(summary['n_loans_triggered_by_pd_rule'].values()):,} loans.** That is a result, "
        f"not a bug, and it is the "
        f"null the pre-registration names: state unemployment moved by between "
        f"{urd['min']:+.1f}pp and {urd['max']:+.1f}pp between issue and the snapshot (median "
        f"{urd['p50']:+.1f}pp), while the rise the lowest swept threshold would need is about "
        f"{summary['ur_rise_needed_for_pd_threshold_pp']['1.5x']:.0f}pp. A reserve model built "
        f"on application data plus one macro variable has no mechanism for a borrower to become "
        f"riskier while the economy improves; the refreshed-FICO rule below does.",
        "",
        _md(null_table, 1),
        "",
        "The required rise is `log(threshold) / beta_ur`: exact for the odds ratio, and within a "
        "fraction of a percent of the lifetime-PD ratio at monthly hazards of a few tenths of a "
        "percent. About 20pp is roughly what the whole country did between February and April "
        "2020 -- which is precisely why the frozen-model test on 2020 is the interesting one.",
        "",
        "Sensitivity to G2's own uncertainty (the PD rule only, at each end of M3's CR2 interval):",
        "",
        _md(ci_table, 4),
        "",
        "## A21: the refreshed-FICO SICR rule, swept 20/40/60",
        "",
        f"Observed origination-minus-refreshed FICO drops: median "
        f"{summary['fico_drop_percentiles']['50']:.0f} points, 90th percentile "
        f"{summary['fico_drop_percentiles']['90']:.0f}, 99th "
        f"{summary['fico_drop_percentiles']['99']:.0f}. The refreshed pull is dated about "
        f"2019-04 (one month after the snapshot) and is the only thing in the whole engine that "
        f"can see a borrower deteriorate after origination; it is used as a staging observable "
        f"at the snapshot, never as a feature of the fitted hazards.",
        "",
        "## Both sweeps",
        "",
        _md(sweep, 4),
        "",
        "## By grade, at the headline staging",
        "",
        _md(by_grade, 2),
        "",
        "## What this does not show",
        "",
        "- The k-month dating lag means no default can be dated before loan age "
        f"{summary['k']}, so a loan younger than that at the snapshot carries no modelled "
        "default risk for its first few months. That understates the 12-month ECL of the "
        "youngest cohort. It is a property of the pre-registered §2.2 dating rule, not a fitted "
        "result.",
        "- G1 (results/g1-review.md) failed its grade-level bar for grade A, 2014 and 2015, "
        "36-month: the recorded overlay is +0.6 to +0.7pp on those cells' 36-month cumulative "
        "default. No overlay is applied to the reserve here -- §2.1 asks for it to be quantified "
        "and disclosed, and that is where it lives.",
        "- No scenario weighting, no forward macro path, and no post-model management overlay.",
        "- Days-past-due is not in this data: the stage-3 proxy counts months since the last "
        "payment instead, which is why §2.5 calls it a proxy.",
        "",
        f"Written by `python -m ecl.engine run` on {summary['fitted_on']}.",
        "",
    ]
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {report_path}")


def _log(summary: dict, pd_only, fico_only, headline, stage3_sens, arm: str = ARM,
         pd_arm_prefix: str = "A10", fico_arm_prefix: str = "A21",
         stage3_arm: str = "A10 stage3 sensitivity 3m") -> None:
    h = summary["headline"]
    base_id = _experiments.log_run(
        arm, "ecl_12m_usd", summary["ecl_12m_usd_performing"], "baseline",
        notes=f"12-month ECL summed over the performing book ({summary['n_loans_on_book']:,} "
              f"loans on the book at {summary['snapshot']} less the stage-3 loans), LGD="
              f"{summary['lgd_mixture']:.4f}, EAD at scheduled balance(age-k) + k months accrued "
              f"interest, discounted at each loan's own rate. Illustrative, not bookable.",
    )
    _experiments.log_run(
        arm, "ecl_lifetime_usd", summary["ecl_lifetime_usd_performing"], "kept", base_id,
        notes="lifetime ECL over the same performing book: every remaining contractual month, "
              "competing-risk marginal PD net of prepayment",
    )
    _experiments.log_run(
        arm, "ecl_lifetime_over_12m", summary["ecl_lifetime_over_12m"], "kept", base_id,
        notes="O2's headline: lifetime / 12-month ECL on the performing book. All-loans variant "
              f"(stage 3 included on both sides) is "
              f"{summary['ecl_lifetime_usd_all_loans'] / summary['ecl_12m_usd_all_loans']:.3f}x, "
              "in results/ecl.json",
    )
    _experiments.log_run(
        arm, "ecl_reserved_usd", h["reserve_usd"], "kept", base_id,
        notes=f"IFRS 9 reserve as staged at the headline configuration (PD ratio >= "
              f"{h['pd_threshold']}x, refreshed-FICO drop >= {h['fico_threshold']} points, "
              f"stage 3 at {h['stage3_months']}+ months since last payment): "
              f"{h['n_stage1']:,}/{h['n_stage2']:,}/{h['n_stage3']:,} loans in stages 1/2/3. "
              f"Reserve if no performing loan were stage 2: "
              f"${h['reserve_no_stage2_usd']:,.0f}. {_NO_SCENARIO_NOTE}",
    )
    _experiments.log_run(
        arm, "ecl_per_1000_lent", h["ecl_per_1000_lent"], "kept", base_id,
        notes=f"the headline reserve per $1,000 originally lent "
              f"(${summary['funded_amnt_usd']:,.0f} funded across the book)",
    )
    _experiments.log_run(
        arm, "sicr_share_of_reserve", h["sicr_share_of_reserve"], "kept", base_id,
        notes="(reserve as staged - reserve if no performing loan were stage 2) / reserve as "
              "staged, at the headline configuration: the share of the reserve that exists only "
              "because of the 'has credit risk increased significantly?' judgement",
    )

    for r in pd_only:
        pd_arm = f"{pd_arm_prefix} SICR pd {r.pd_threshold:g}x"
        _experiments.log_run(
            pd_arm, "ecl_reserved_usd", r.reserve_usd, "kept", base_id,
            notes=f"PD-ratio SICR rule alone (refreshed-FICO rule off), threshold "
                  f"{r.pd_threshold:g}x: {r.n_stage2:,} stage 2 of "
                  f"{summary['n_loans_on_book']:,} ({r.n_stage2_pd_rule:,} of them by the PD "
                  f"rule, the rest by the 30-DPD backstop). {_SICR_MACRO_NOTE}",
        )
        _experiments.log_run(
            pd_arm, "sicr_share_of_reserve", r.sicr_share_of_reserve, "kept", base_id,
            notes=f"PD-ratio SICR rule alone at {r.pd_threshold:g}x; "
                  f"reserve if no performing loan were stage 2 = "
                  f"${r.reserve_no_stage2_usd:,.0f}",
        )
    for r in fico_only:
        fico_arm = f"{fico_arm_prefix} SICR fico {r.fico_threshold:g}"
        _experiments.log_run(
            fico_arm, "ecl_reserved_usd", r.reserve_usd, "kept", base_id,
            notes=f"refreshed-FICO SICR rule alone (PD-ratio rule off), drop >= "
                  f"{r.fico_threshold:g} points vs origination: {r.n_stage2:,} stage 2 of "
                  f"{summary['n_loans_on_book']:,} ({r.n_stage2_fico_rule:,} of them by the FICO "
                  f"rule, the rest by the 30-DPD backstop)",
        )
        _experiments.log_run(
            fico_arm, "sicr_share_of_reserve", r.sicr_share_of_reserve, "kept", base_id,
            notes=f"refreshed-FICO SICR rule alone at a {r.fico_threshold:g}-point drop; this is "
                  f"the arm A21 exists for -- an application-data-only spine cannot see a "
                  f"borrower deteriorate, refreshed bureau data can",
        )
    _experiments.log_run(
        stage3_arm, "ecl_reserved_usd", stage3_sens.reserve_usd, "kept", base_id,
        notes=f"§2.5's named stage-3 sensitivity: Late 31-120 with >= "
              f"{STAGE3_MONTHS_SENSITIVITY} months since the last payment instead of "
              f"{STAGE3_MONTHS}, headline SICR thresholds otherwise. Stage 3 goes from "
              f"{h['n_stage3']:,} to {stage3_sens.n_stage3:,} loans",
    )
    _experiments.log_run(
        stage3_arm, "sicr_share_of_reserve", stage3_sens.sicr_share_of_reserve,
        "kept", base_id, notes="same configuration as the row above",
    )
    print("logged to results/experiments.csv")


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m ecl.engine",
        description="Stage and reserve the 2019-03 book (plan §2.5/§2.6, menu A10 + A21).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="stage every open loan, sweep both SICR rules, write "
                                   "results/ecl_*.csv + results/ecl.md")
    r.add_argument("--k", default="auto", help="int, or 'auto' to read results/k.json (default)")
    r.add_argument("--ur-shift", type=float, default=0.0,
                   help="flat shift in percentage points of unemployment applied to every "
                        "projected month's default hazard through beta_ur (default 0: the "
                        "registered base-conditions run). A11/A12's hook, not a tuning knob")
    r.add_argument("--no-log", action="store_true",
                   help="write the tables and the report but append nothing to "
                        "results/experiments.csv")
    args = p.parse_args(argv)
    if args.cmd == "run":
        run(k_arg=args.k, ur_shift=args.ur_shift, log=not args.no_log)


if __name__ == "__main__":
    main()
