"""A11: state-UR scenarios + probability-weighted ECL. A12: stress uplift with CIs.

Builds on the ECL engine (ecl.engine): this module fits nothing and reads only already-committed
outputs -- the M0 hazards (data/processed/models/m0.pkl), the LGD mixture (results/lgd_fit.json)
and the macro ladder (results/g2.json), all gated behind `ecl.gate.require_preregistered` at the
step that fitted them. Like ecl.engine itself, this module does not call the gate again: there is
nothing left for it to gate (ecl.engine's own docstring makes the same point).

Four scenarios (base/upside/adverse/severe), weights 40/30/20/10 (registered in
plans/preregistration.md), paths from the same file's §2.7: piecewise-linear national unemployment
shocks, added uniformly to every state's 2019-03 level (the macro ladder's beta_ur is a single
national elasticity -- M3 does not fit a per-state slope, M5 does but is not the registered rung
-- so a national shock moves every state's loans through the same logit shift; only each state's
*level*, used solely for the out-of-range flag below, differs by state).

The shock enters the default hazard exactly the way ecl.engine's PD-ratio SICR test does it:
logit(h_scenario) = logit(h_M0) + beta_ur * delta_ur(month_ahead), where delta_ur is read off the
scenario's path at the calendar month `month_ahead` months after the snapshot (the same for every
loan, since the shock is national). beta_ur is M3's point estimate throughout -- the same
registered rung ecl.engine's headline PD-ratio SICR test reads -- with the stress section (A12)
also evaluated at M3's CR2 interval, because G2's verdict (results/g2.json) is "not identified"
and §2.4 says the stress test in that case runs at the CI bounds, not only at the point estimate.

Every number here is "a relative-shock elasticity transferred to a national shock" (plan wording
rule), never a forecast: DFAST's own scenarios "are not forecasts" either.

Run as: python -m ecl.scenarios run
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data as _data
from . import engine as _engine
from . import experiments as _experiments
from . import fit as _fit
from . import publish as _publish

ARM_SCENARIOS = "A11 scenarios"
ARM_WEIGHT_SWEEP = "A11 weight sweep"
ARM_STRESS = "A12 stress"
REPORT_PATH = Path("results/scenarios.md")
SUMMARY_PATH = Path("results/scenarios.json")

#: plans/preregistration.md §2.7 (registered): base/upside/adverse/severe. The weight
#: sweep below is reported separately and does not change this registration.
REGISTERED_WEIGHTS = {"base": 0.40, "upside": 0.30, "adverse": 0.20, "severe": 0.10}

#: plans/preregistration.md §2.7 path proposals, as (months_after_snapshot, national UR delta in
#: percentage points) breakpoints. np.interp extrapolates flat past the last breakpoint, which is
#: exactly "held flat thereafter" / "held there" in the registered wording -- no separate "flat
#: tail" logic is needed.
SCENARIO_BREAKPOINTS = {
    "base": ([0, 1], [0.0, 0.0]),
    "upside": ([0, 12], [0.0, -0.5]),
    "adverse": ([0, 21, 39], [0.0, 3.2, 2.5]),
    "severe": ([0, 21, 39], [0.0, 6.2, 4.8]),
}
SCENARIOS = tuple(SCENARIO_BREAKPOINTS)

#: A12's "stress" scenario is Severe: the DFAST "severely adverse" shock is the one built for
#: capital stress testing, and it is the one the registered weights give the smallest probability
#: (10%) -- the textbook stress-test pairing of "most severe, least likely".
STRESS_SCENARIO = "severe"

#: The single-scenario half of the base/downside disclosure pair, which the engine (A10) leaves
#: to this module. Adverse (20% weight) is the more probable of the two
#: downside paths and is the one typically labelled "downside scenario" in bank disclosures;
#: Severe is kept for A12's stress number so the two halves read as distinct exhibits
#: rather than the same scenario doing double duty. The rejected alternative was Severe for both.
DOWNSIDE_SCENARIO = "adverse"

#: preregistration §2.7 caveat: flag any state-month whose projected level would exceed roughly
#: this, under the Severe path, as outside the model's training range.
OUT_OF_RANGE_UR_PP = 14.0

#: A11's weight sweep (menu A11: "weight sweep ... reported separately"). The registered weights
#: are always included as the first row. The rest are reversible choices: a flat
#: sweep (equal weights), the registered set with Upside zeroed out and the rest renormalised
#: (what the weighted ECL would be if nobody believed a 2019-era soft landing), a downside-heavy
#: set and a base-heavy set, spanning the plausible range a risk committee might actually propose.
_denom_no_upside = 1.0 - REGISTERED_WEIGHTS["upside"]
WEIGHT_SETS = {
    "registered_40_30_20_10": dict(REGISTERED_WEIGHTS),
    "equal_25_25_25_25": {s: 0.25 for s in SCENARIOS},
    "no_upside_renormalized": {
        s: (0.0 if s == "upside" else REGISTERED_WEIGHTS[s] / _denom_no_upside) for s in SCENARIOS
    },
    "downside_heavy_20_10_40_30": {"base": 0.20, "upside": 0.10, "adverse": 0.40, "severe": 0.30},
    "base_heavy_60_20_15_5": {"base": 0.60, "upside": 0.20, "adverse": 0.15, "severe": 0.05},
}

_STRESS_LABEL_NOTE = (
    'Labelled "relative-shock elasticity transferred to a national shock" throughout (plan '
    "wording rule, work-order.md): this is M3's state-UR coefficient (fitted on realised "
    "2007-2019 state unemployment moves) applied to a hypothetical forward national shock it "
    "never saw fitted against. It is not a forecast of 2019-2024 loss rates, in the same sense "
    'the Fed states its own DFAST scenarios "are not forecasts".'
)

_G2_CI_NOTE = (
    'G2\'s verdict (results/g2.json) is "not identified": M3\'s CR2 interval covers numbers '
    "close to zero and M5's beta sits far outside +/-50% of M3's (plans/preregistration.md "
    "§2.4). Per that section, the stress test is run at M3's CI bounds, not only at the point "
    "estimate -- the range below is the primary result, the point estimate is context."
)

_M1_M2_NOTE = (
    "M1 (national UR, no state structure) and M2 (state UR + state FE, no calendar FE) are both "
    "period-confounded by construction (results/g2.json spec text): across 2007-2019, national "
    "unemployment fell for most of the panel while Lending Club's vintage mix and marketing "
    "shifted, so a rung with no calendar control reads part of that secular co-movement as the "
    "UR effect. M1's point estimate (results/g2.json) is actually negative, i.e. the naive "
    "specification says rising unemployment *lowers* default risk -- backwards, and exactly the "
    "confound §2.4 names before any fit was run. Shown here as an upper/naive reference only, "
    "never as a substitute for the M3-at-CI-bounds number above."
)


# ---------------------------------------------------------------------------
# scenario paths
# ---------------------------------------------------------------------------

def scenario_delta(scenario: str, months_ahead) -> np.ndarray:
    """National UR delta (percentage points) at each month after the snapshot, for `scenario`.

    `months_ahead` may be a scalar or array; 1 is the first month after the snapshot. Flat
    extrapolation past the last breakpoint is np.interp's default behaviour for x beyond xp's
    range, which is exactly the registered paths' "held flat thereafter".
    """
    xp, fp = SCENARIO_BREAKPOINTS[scenario]
    return np.interp(np.asarray(months_ahead, dtype=float), xp, fp)


def weighted_path_delta(weights: dict, months_ahead) -> np.ndarray:
    """The probability-weighted *path*: sum_s weights[s] * scenario_delta(s, months_ahead).

    Distinct from the probability-weighted *ECL* -- see `nonlinearity_gap_usd` in `run()`. Because
    the default hazard is a nonlinear (logistic) function of this delta, blending the paths first
    and then pricing is not the same as pricing each path and then blending the prices; the gap
    between the two is the whole point of computing both.
    """
    months_ahead = np.asarray(months_ahead, dtype=float)
    out = np.zeros_like(months_ahead)
    for s, w in weights.items():
        out = out + w * scenario_delta(s, months_ahead)
    return out


def build_scenario_hazards(h_default: np.ndarray, beta_ur: float, delta_ur: np.ndarray) -> np.ndarray:
    """h_default shifted by beta_ur * delta_ur(month_ahead), broadcast across every profile.

    `delta_ur` has one entry per month-ahead column of `h_default` (shape (MAX_MONTHS,)); it is
    the same for every profile/loan because the shock is a national one. Structural zeros (no
    default below age k, none past the contract's end -- ecl.fit's two risk-set rules) are left at
    exactly zero by `ecl.engine._shift_default_hazard`, which this reuses rather than
    re-implementing: a scenario cannot make a structurally impossible default possible.
    """
    return _engine._shift_default_hazard(h_default, beta_ur * np.asarray(delta_ur)[None, :])


# ---------------------------------------------------------------------------
# reserve at one hazard curve
# ---------------------------------------------------------------------------

def _reserve(pop: pd.DataFrame, pd_matrix: np.ndarray, k: int, lgd: float,
            is1: np.ndarray, is2: np.ndarray, is3: np.ndarray, stage3_ecl: np.ndarray) -> float:
    """The IFRS 9 reserve under one hazard curve, at a *fixed* staging split.

    Staging is computed once, from the registered base-conditions PD ratio (ecl.engine's own
    headline configuration), and held fixed across every scenario here -- exactly as the
    engine records: "staging stays as of 2019-03, which is what §2.5 registers", scenarios only
    reprice the hazard, they do not restage the book under hypothetical future conditions.
    """
    e12, elt, _ = _engine.loan_ecl(pop, pd_matrix, k, lgd)
    return float(stage3_ecl[is3].sum() + elt[is2].sum() + e12[is1].sum())


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------

def run(k_arg: str = "auto", loans_path: str = _engine.LOANS_PATH, out_dir: str = "results",
        log: bool = True) -> dict:
    k = _engine._resolve_k(k_arg)
    snapshot = _data.SNAPSHOT
    lgd = float(_engine._load_lgd()["lgd_mixture"])
    macro = _engine._load_beta_ur()
    beta_ur = macro["beta_ur"]
    g2 = json.loads(Path("results/g2.json").read_text(encoding="utf-8"))
    beta_m1 = next(r["beta_ur"] for r in g2["rungs"] if r["model"] == "M1")
    beta_m2 = next(r["beta_ur"] for r in g2["rungs"] if r["model"] == "M2")

    print(f"k={k}, LGD={lgd:.4f}, beta_ur={beta_ur:+.5f} ({macro['rung']}, verdict "
          f"'{macro['verdict']}'), M1 beta_ur={beta_m1:+.5f}, M2 beta_ur={beta_m2:+.5f}")

    loans = _data.load_loans(loans_path)
    pop = _engine.open_book(loans, k, snapshot)
    del loans
    n_loans = len(pop)
    print(f"{n_loans:,} loans on the book at {_data.month_label(snapshot)}")

    prof = _engine._profiles(pop)
    pop = pop.merge(prof[_engine.PROFILE_COLUMNS + ["profile_id"]],
                    on=_engine.PROFILE_COLUMNS, how="left")
    h_default, h_prepay = _engine.profile_hazards(_fit.load_m0(), prof)

    # staging, fixed once at the registered base-conditions PD ratio (ecl.engine's headline rule)
    ur = _engine._state_ur_wide()
    pairs = _engine.pd_ratio_table(pop, prof, h_default, h_prepay, beta_ur, ur, snapshot)
    pop = pop.merge(
        pairs[["profile_id", "state", "pd_ratio"]], on=["profile_id", "state"], how="left",
    )
    st = _engine.stage_vector(pop, _engine.HEADLINE_PD_THRESHOLD, _engine.HEADLINE_FICO_THRESHOLD)
    is1, is2, is3 = (st == 1), (st == 2), (st == 3)
    print(f"  staging (fixed across scenarios): {int(is1.sum()):,} / {int(is2.sum()):,} / "
          f"{int(is3.sum()):,} stage 1/2/3")

    # base scenario (zero shock) also supplies ead_now -> stage3_ecl, reused by every scenario
    months = np.arange(1, _engine.MAX_MONTHS + 1, dtype=float)
    pd_matrix_base = _engine.marginal_default(h_default, h_prepay)
    e12_base, elt_base, ead_now = _engine.loan_ecl(pop, pd_matrix_base, k, lgd)
    stage3_ecl = lgd * ead_now
    ecl_by_scenario = {
        "base": float(stage3_ecl[is3].sum() + elt_base[is2].sum() + e12_base[is1].sum()),
    }
    for s in ("upside", "adverse", "severe"):
        delta = scenario_delta(s, months)
        h_s = build_scenario_hazards(h_default, beta_ur, delta)
        pd_matrix_s = _engine.marginal_default(h_s, h_prepay)
        ecl_by_scenario[s] = _reserve(pop, pd_matrix_s, k, lgd, is1, is2, is3, stage3_ecl)
    print(f"  scenario reserves: {({s: round(v) for s, v in ecl_by_scenario.items()})}")

    ecl_weighted_usd = _engine.weighted(ecl_by_scenario, REGISTERED_WEIGHTS)
    ecl_base_only_usd = ecl_by_scenario["base"]
    ecl_downside_only_usd = ecl_by_scenario[DOWNSIDE_SCENARIO]

    # the weight sweep: same four scenario reserves, different weights
    weight_sweep_rows = []
    for label, weights in WEIGHT_SETS.items():
        w_ecl = _engine.weighted(ecl_by_scenario, weights)
        weight_sweep_rows.append({
            "weight_set": label, "n_loans": n_loans,
            "w_base": weights["base"], "w_upside": weights["upside"],
            "w_adverse": weights["adverse"], "w_severe": weights["severe"],
            "ecl_weighted_usd": w_ecl,
        })
    weight_sweep = pd.DataFrame(weight_sweep_rows)
    _publish.check_table(weight_sweep)

    # the non-linearity gap: weighted ECL minus ECL at the single weighted-average path
    blended_delta = weighted_path_delta(REGISTERED_WEIGHTS, months)
    h_blend = build_scenario_hazards(h_default, beta_ur, blended_delta)
    pd_matrix_blend = _engine.marginal_default(h_blend, h_prepay)
    ecl_at_weighted_path_usd = _reserve(pop, pd_matrix_blend, k, lgd, is1, is2, is3, stage3_ecl)
    nonlinearity_gap_usd = ecl_weighted_usd - ecl_at_weighted_path_usd
    print(f"  ecl_weighted_usd={ecl_weighted_usd:,.0f}, ecl_at_weighted_path_usd="
          f"{ecl_at_weighted_path_usd:,.0f}, nonlinearity_gap_usd={nonlinearity_gap_usd:,.0f}")

    # A12: stress uplift (Severe vs Base), at M3's point estimate and CR2 interval
    stress_rows = []
    for label, beta in (("point", beta_ur), ("ci_lo", macro["ci_lo"]), ("ci_hi", macro["ci_hi"])):
        delta = scenario_delta(STRESS_SCENARIO, months)
        h_s = build_scenario_hazards(h_default, beta, delta)
        pd_matrix_s = _engine.marginal_default(h_s, h_prepay)
        reserve_s = _reserve(pop, pd_matrix_s, k, lgd, is1, is2, is3, stage3_ecl)
        uplift_pct = 100.0 * (reserve_s - ecl_base_only_usd) / ecl_base_only_usd
        stress_rows.append({
            "beta_ur_source": label, "beta_ur": beta, "n_loans": n_loans,
            "reserve_usd": reserve_s, "stress_uplift_pct": uplift_pct,
        })
    stress_point = stress_rows[0]["stress_uplift_pct"]
    stress_lo = min(stress_rows[1]["stress_uplift_pct"], stress_rows[2]["stress_uplift_pct"])
    stress_hi = max(stress_rows[1]["stress_uplift_pct"], stress_rows[2]["stress_uplift_pct"])

    for label, beta, src in (("m1", beta_m1, "M1"), ("m2", beta_m2, "M2")):
        delta = scenario_delta(STRESS_SCENARIO, months)
        h_s = build_scenario_hazards(h_default, beta, delta)
        pd_matrix_s = _engine.marginal_default(h_s, h_prepay)
        reserve_s = _reserve(pop, pd_matrix_s, k, lgd, is1, is2, is3, stage3_ecl)
        uplift_pct = 100.0 * (reserve_s - ecl_base_only_usd) / ecl_base_only_usd
        stress_rows.append({
            "beta_ur_source": label, "beta_ur": beta, "n_loans": n_loans,
            "reserve_usd": reserve_s, "stress_uplift_pct": uplift_pct,
        })
    stress_table = pd.DataFrame(stress_rows)
    _publish.check_table(stress_table)
    print(f"  stress (severe vs base): point={stress_point:+.2f}%, "
          f"CI=[{stress_lo:+.2f}%, {stress_hi:+.2f}%], "
          f"M1-reference={stress_table.iloc[3]['stress_uplift_pct']:+.2f}%, "
          f"M2-reference={stress_table.iloc[4]['stress_uplift_pct']:+.2f}%")

    # preregistration §2.7 caveat: does Severe push any state above the out-of-range line?
    severe_peak_pp = float(max(SCENARIO_BREAKPOINTS["severe"][1]))
    ur_now = ur[ur["cal_m"] == snapshot][["state", "ur_value"]].copy()
    ur_now["projected_peak_ur"] = ur_now["ur_value"] + severe_peak_pp
    out_of_range_states = ur_now.loc[
        ur_now["projected_peak_ur"] > OUT_OF_RANGE_UR_PP, "state"
    ].sort_values().tolist()

    scenario_table = pd.DataFrame([
        {"scenario": s, "n_loans": n_loans, "weight": REGISTERED_WEIGHTS[s],
         "peak_national_ur_delta_pp": float(max(SCENARIO_BREAKPOINTS[s][1], key=abs)),
         "reserve_usd": ecl_by_scenario[s]}
        for s in SCENARIOS
    ])
    _publish.check_table(scenario_table)

    summary = {
        "k": k, "snapshot": _data.month_label(snapshot), "n_loans_on_book": n_loans,
        "lgd_mixture": lgd, "beta_ur": macro, "beta_m1": beta_m1, "beta_m2": beta_m2,
        "weights": REGISTERED_WEIGHTS,
        "ecl_by_scenario_usd": ecl_by_scenario,
        "ecl_weighted_usd": ecl_weighted_usd,
        "ecl_base_only_usd": ecl_base_only_usd,
        "ecl_downside_only_usd": ecl_downside_only_usd,
        "downside_scenario": DOWNSIDE_SCENARIO,
        "ecl_at_weighted_path_usd": ecl_at_weighted_path_usd,
        "nonlinearity_gap_usd": nonlinearity_gap_usd,
        "stress_scenario": STRESS_SCENARIO,
        "stress_uplift_pct": stress_point,
        "stress_uplift_pct_lo": stress_lo,
        "stress_uplift_pct_hi": stress_hi,
        "stress_uplift_pct_m1_reference": float(stress_table.iloc[3]["stress_uplift_pct"]),
        "stress_uplift_pct_m2_reference": float(stress_table.iloc[4]["stress_uplift_pct"]),
        "out_of_range_ur_pp": OUT_OF_RANGE_UR_PP,
        "severe_peak_national_ur_delta_pp": severe_peak_pp,
        "out_of_range_states_at_severe_peak": out_of_range_states,
        "g2_ci_note": _G2_CI_NOTE,
        "m1_m2_note": _M1_M2_NOTE,
        "stress_label_note": _STRESS_LABEL_NOTE,
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    scenario_table.to_csv(out / "scenarios_by_path.csv", index=False)
    weight_sweep.to_csv(out / "scenarios_weight_sweep.csv", index=False)
    stress_table.to_csv(out / "scenarios_stress.csv", index=False)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_report(summary, scenario_table, weight_sweep, stress_table)

    if log:
        _log(summary, weight_sweep, stress_table)
    return summary


# ---------------------------------------------------------------------------
# report + logging
# ---------------------------------------------------------------------------

def _write_report(summary, scenario_table, weight_sweep, stress_table) -> None:
    lines = [
        "# A11/A12: scenarios, weighted ECL and stress with CIs",
        "",
        f"Snapshot {summary['snapshot']}; k = {summary['k']}; "
        f"LGD = {summary['lgd_mixture']:.4f}; beta_ur = {summary['beta_ur']['beta_ur']:+.5f} "
        f"({summary['beta_ur']['rung']}, verdict '{summary['beta_ur']['verdict']}').",
        "",
        "**Illustrative, not a bookable reserve. US unsecured consumer loans "
        "(LendingClub, issued 2007-2018, snapshot March 2019). Aggregates only; no published "
        "cell under 100 loans.**",
        "",
        "## The four scenarios (plans/preregistration.md §2.7)",
        "",
        _engine._md(scenario_table, 4),
        "",
        f"Probability-weighted ECL (IFRS 9 §5.5.17), weights "
        f"{int(100*summary['weights']['base'])}/{int(100*summary['weights']['upside'])}/"
        f"{int(100*summary['weights']['adverse'])}/{int(100*summary['weights']['severe'])} "
        "(base/upside/adverse/severe, registered): "
        f"**${summary['ecl_weighted_usd']:,.0f}**.",
        "",
        f"The CIBC-style base/downside pair: base-only **${summary['ecl_base_only_usd']:,.0f}**, "
        f"downside-only ({summary['downside_scenario']}) "
        f"**${summary['ecl_downside_only_usd']:,.0f}**.",
        "",
        "## The non-linearity gap",
        "",
        f"ECL at the single probability-weighted *path* (blend the four UR paths month by month, "
        f"then price once): **${summary['ecl_at_weighted_path_usd']:,.0f}**. The weighted ECL "
        f"above prices each scenario separately and then blends the *money*. The gap, "
        f"**${summary['nonlinearity_gap_usd']:,.0f}**, exists because the default hazard is a "
        "non-linear (logistic) function of the UR shock: pricing the average path understates "
        "the probability-weighted loss whenever the hazard's response is convex over the range "
        "the four scenarios span. A near-zero gap would say the engine is close to linear over "
        "that range; it is not assumed to be.",
        "",
        "## A11 weight sweep",
        "",
        _engine._md(weight_sweep, 4),
        "",
        "The registered weights are my registered starting point, not re-opened by this "
        "sweep; the alternative sets span plausible risk-committee positions, from no credit for "
        "the upside case to a downside-heavy allocation, to show how much the number moves.",
        "",
        "## A12: stress uplift, Severe vs Base",
        "",
        _engine._md(stress_table, 4),
        "",
        f"**Stress losses rise {summary['stress_uplift_pct']:+.1f}% at M3's point estimate "
        f"(range {summary['stress_uplift_pct_lo']:+.1f}% to "
        f"{summary['stress_uplift_pct_hi']:+.1f}% across M3's CR2 interval).**",
        "",
        _G2_CI_NOTE,
        "",
        f"Period-confounded references, not substitutes for the number above: using M1's beta "
        f"would read {summary['stress_uplift_pct_m1_reference']:+.1f}%, and M2's beta "
        f"{summary['stress_uplift_pct_m2_reference']:+.1f}%.",
        "",
        _M1_M2_NOTE,
        "",
        _STRESS_LABEL_NOTE,
        "",
        "## Training-range caveat",
        "",
        f"The Severe path's peak national shock is {summary['severe_peak_national_ur_delta_pp']:g}"
        f"pp. Adding that to each state's own 2019-03 unemployment level, "
        + (
            f"**{len(summary['out_of_range_states_at_severe_peak'])} state(s) would cross "
            f"{summary['out_of_range_ur_pp']:g}% unemployment** at the peak: "
            f"{', '.join(summary['out_of_range_states_at_severe_peak'])}. Those state-months sit "
            "outside anything the state-UR panel was fitted on, per the 2020 test's honesty "
            "rule applied here to the main engine's own scenario grid (not the 2020 freeze "
            "itself)."
            if summary["out_of_range_states_at_severe_peak"]
            else f"no state crosses {summary['out_of_range_ur_pp']:g}% unemployment at the peak."
        ),
        "",
        "## What this does not show",
        "",
        "- Staging is fixed at the 2019-03 snapshot (ecl.engine's registered PD-ratio and "
        "refreshed-FICO rules). Scenarios reprice the hazard; they do not restage the book under "
        "hypothetical future conditions -- §2.5 registers staging as of the snapshot, not under a "
        "scenario.",
        "- Prepayment and EAD are identical across every scenario: only the default hazard's "
        "logit moves. The plan's macro ladder has no prepay-side term to move it with.",
        "- Each scenario moves national unemployment only; LGD, the macro ladder's own state fixed "
        "effects, and every other engine input are held at their 2019-03 fitted values.",
        "",
        "Written by `python -m ecl.scenarios run`.",
        "",
    ]
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {REPORT_PATH}")


def _log(summary: dict, weight_sweep: pd.DataFrame, stress_table: pd.DataFrame) -> None:
    base_id = _experiments.log_run(
        ARM_SCENARIOS, "ecl_weighted_usd", summary["ecl_weighted_usd"], "baseline",
        notes=f"probability-weighted ECL across base/upside/adverse/severe, weights "
              f"{summary['weights']} (registered in plans/preregistration.md §2.7). "
              f"Per-scenario reserves: {summary['ecl_by_scenario_usd']}. Illustrative, not "
              f"bookable.",
    )
    _experiments.log_run(
        ARM_SCENARIOS, "ecl_base_only_usd", summary["ecl_base_only_usd"], "kept", base_id,
        notes="reserve under the Base scenario alone (realised 2019-03 state UR levels held "
              "flat, i.e. zero macro shock) -- the base half of the CIBC-style disclosure pair",
    )
    _experiments.log_run(
        ARM_SCENARIOS, "ecl_downside_only_usd", summary["ecl_downside_only_usd"], "kept", base_id,
        notes=f"reserve under the {summary['downside_scenario']} scenario alone -- the downside "
              "half of the CIBC-style pair (ecl.engine leaves this half to this module); "
              "Severe is reserved for the A12 stress number below so the two exhibits are "
              "distinct scenarios, not the same one twice",
    )
    for s, v in summary["ecl_by_scenario_usd"].items():
        _experiments.log_run(
            ARM_SCENARIOS, f"ecl_scenario_{s}_usd", v, "kept", base_id,
            notes=f"the {s} scenario's reserve, priced from its own UR path "
                  f"(plans/preregistration.md §2.7), staging fixed as of 2019-03",
        )
    _experiments.log_run(
        ARM_SCENARIOS, "ecl_at_weighted_path_usd", summary["ecl_at_weighted_path_usd"], "kept",
        base_id,
        notes="ECL priced from the single probability-weighted UR path (blend the four paths "
              "month by month, then price once) -- the comparison point for the non-linearity "
              "gap, not a disclosed reserve in its own right",
    )
    _experiments.log_run(
        ARM_SCENARIOS, "nonlinearity_gap_usd", summary["nonlinearity_gap_usd"], "kept", base_id,
        notes="ecl_weighted_usd - ecl_at_weighted_path_usd: how much probability-weighting the "
              "money differs from pricing the probability-weighted path, i.e. the convexity of "
              "the engine's loss response to the UR shock over the range the four scenarios span",
    )

    for _, row in weight_sweep.iterrows():
        _experiments.log_run(
            ARM_WEIGHT_SWEEP, "ecl_weighted_usd", row["ecl_weighted_usd"], "kept", base_id,
            notes=f"weight set '{row['weight_set']}' (base/upside/adverse/severe = "
                  f"{row['w_base']:.2f}/{row['w_upside']:.2f}/{row['w_adverse']:.2f}/"
                  f"{row['w_severe']:.2f}), same four scenario reserves as the registered run",
        )

    stress_id = _experiments.log_run(
        ARM_STRESS, "stress_uplift_pct", summary["stress_uplift_pct"], "baseline",
        notes=f"Severe vs Base reserve, % uplift, at M3's point beta_ur "
              f"({summary['beta_ur']['beta_ur']:+.5f}). {_STRESS_LABEL_NOTE}",
    )
    _experiments.log_run(
        ARM_STRESS, "stress_uplift_pct_lo", summary["stress_uplift_pct_lo"], "kept", stress_id,
        notes=f"same, at M3's CR2 interval bound giving the lower uplift. {_G2_CI_NOTE}",
    )
    _experiments.log_run(
        ARM_STRESS, "stress_uplift_pct_hi", summary["stress_uplift_pct_hi"], "kept", stress_id,
        notes=f"same, at M3's CR2 interval bound giving the higher uplift. {_G2_CI_NOTE}",
    )
    _experiments.log_run(
        ARM_STRESS, "stress_uplift_pct_m1_reference",
        summary["stress_uplift_pct_m1_reference"], "dead-end", stress_id,
        notes=f"period-confounded reference only, not usable as a stress estimate. "
              f"{_M1_M2_NOTE}",
    )
    _experiments.log_run(
        ARM_STRESS, "stress_uplift_pct_m2_reference",
        summary["stress_uplift_pct_m2_reference"], "dead-end", stress_id,
        notes=f"period-confounded reference only, not usable as a stress estimate. "
              f"{_M1_M2_NOTE}",
    )
    _experiments.log_run(
        ARM_STRESS, "n_states_above_training_range_severe",
        len(summary["out_of_range_states_at_severe_peak"]), "kept", stress_id,
        notes=f"states whose 2019-03 UR level plus the Severe path's "
              f"{summary['severe_peak_national_ur_delta_pp']:g}pp peak shock would exceed "
              f"{summary['out_of_range_ur_pp']:g}% unemployment: "
              f"{summary['out_of_range_states_at_severe_peak']}",
    )
    print("logged to results/experiments.csv")


def main(argv=None):
    import argparse

    p = argparse.ArgumentParser(
        prog="python -m ecl.scenarios",
        description="A11 scenarios + weighted ECL; A12 stress with CIs (menu A11/A12).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="price the four scenarios, the weighted ECL, the weight "
                                   "sweep and the A12 stress range; write results/scenarios_*")
    r.add_argument("--k", default="auto", help="int, or 'auto' to read results/k.json (default)")
    r.add_argument("--no-log", action="store_true",
                   help="write the tables and report but append nothing to "
                        "results/experiments.csv")
    args = p.parse_args(argv)
    if args.cmd == "run":
        run(k_arg=args.k, log=not args.no_log)


if __name__ == "__main__":
    main()
