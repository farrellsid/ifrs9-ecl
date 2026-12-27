> **Planner note (Claude, 2026-06-16 04:50), read this first.**
> - The T5 worker wrote this draft. The foreman discards a parked task's files, so I recovered
>   the text from the task's evidence diff and saved it here.
> - I made two edits. Everything else is the worker's text, checked against the plan's §2:
>   1. §2.7 V2/A13: the plan said "refit the score band". My decision P4 made the band a fixed
>      FICO binning, so there is nothing to refit. The line now says so.
>   2. §2.7 cell counts: the plan's "about 6M cells" is replaced by T3's actual counts.
> - **Update 2026-06-16, later (Claude, at Farrell's request):** the adverse and severe paths
>   now follow the Fed's 2019 stress scenarios (DFAST, published Feb 2019, before the snapshot).
>   Must-verify items 1, 5 and 7 are updated with what the web lookup found, with its limits
>   stated. Items 4 (LendingClub redistribution terms) and 6 (FHFA series IDs) are still open.
> - **Your call:** whether these paths and wording are what you want to commit.
> - **How to commit:**
>   1. Run `py -m factory.foreman pause` from the HQ root.
>   2. Copy this file to `D:/Projects/hq-factory-worktrees/ifrs9/plans/preregistration.md`.
>      This note can stay in or go.
>   3. In that folder, run `git add plans/preregistration.md` and then
>      `git commit -m "pre-registration"`.
>   4. Run `py -m factory.foreman unpause`, then `py -m factory.foreman requeue ifrs9 T5`.
>   - Pausing first stops a running IFRS 9 task from colliding with your commit.
>   - Or tell me "commit it" and say which paths you want, but the plan says this commit
>     should be yours.

# Pre-registration draft (T5) — for Farrell to review and commit as `plans/preregistration.md`

Source: `fin-ecl-ifrs9-scenarios/plans/eval-plan-final.md` §2 (binding), with k and the D9(b)
value filled from T2 (`results/k.json`, `results/k_evidence.md`), tier/weights from planner
decision P1 (`factory/projects/ifrs9/decisions.md`), and the 2020-showpiece wording rules from
D2 / `fable-judge.md` §2.3 carried forward for anything this file touches that bears on it.

Nothing is fitted until this file (unchanged, or Farrell's edited version) is committed at
`plans/preregistration.md`. `ecl.gate.require_preregistered` checks only that the file exists,
is tracked, and is clean — it does not check content — so the content below is the actual
commitment, enforced by discipline and by the locked test that scans the code for the gate call.

**Tier:** LEAN-full (Farrell, 2026-06-16). **Scenario weights:** base/upside/adverse/severe =
40/30/20/10 (Farrell, 2026-06-16, accepted as the starting point; the weight sweep is reported
separately and does not change this registration).

---

## 2.1 G1, the PD spine (model M0, no macro)

- **k is fixed by A1, once:** the smallest months-since-last-payment gap at which more than 20%
  of non-settled charge-offs show recoveries > 0, minus 1.
  - **k = 6** (results/k.json, results/k_evidence.md). Evidence: recoveries>0 share is 6.4% at
    gap=6, 22.1% at gap=7 — 7 is the first gap to clear 20%, so k = 7 − 1 = 6.
  - **Sensitivity value: k = 5** (the only other value in {5, 6}; not a retry, run once as a
    fixed alternative per §2.1 and A17).
- **Test.** For the 36-month 2014 and 2015 vintages, estimate the vintage effect from loan ages
  1-12 only, then predict cumulative default at months 24 and 36.
- **Pass requires all of:**
  - portfolio |pred − obs| ≤ 1.0 pp at both horizons, for both vintages;
  - obs/exp in [0.85, 1.15] for grades A-D;
  - grades E-G reported only (no pass/fail bar on them).
- **Also reported:** the unseasoned forecast (vintage FE carried forward from 2013) as a drift
  exhibit, alongside the adversary's finding that grade E 36-month charge-offs moved from 23.3%
  to 32.8% across vintages.
- **On fail:** the project continues as "a PD spine with documented overlay" — a quantified,
  disclosed vintage-level post-model adjustment, the way banks do it. This is not a D9 trigger.
- **Benchmark:** Aalen-Johansen cumulative incidence of default (not 1 − Kaplan-Meier), per
  planner decision P5 — competing prepayment biases 1−KM upward wherever prepayment is common.
  T4 reports 1−KM for grade C only, to show the size of that bias (36m gap: 7.75pp, logged as
  `aj_vs_1minuskm_gap_pp_36m` in results/experiments.csv).

## 2.2 Default-date rule

- Default month = min(last payment, settlement-flag date) + k, for settled loans.
- Default month = last payment + k, otherwise.
- Charge-offs with no payment at all use issue month + k (the fallback of last resort — see
  §2.3(b) below).
- All default months are capped at 2019-03 (the snapshot).
- Prepay = Fully Paid with the last payment ≥ 3 months before maturity.
- Censored: matured loans, and loans open at 2019-03.
- Excluded: IA (state) and "does not meet the credit policy" loans, with a sensitivity run that
  includes them.

## 2.3 What triggers D9's switch to pd-drift

Only one of these two triggers the switch; failing G1's §2.1 tolerance is **not** a trigger —
that produces an overlay, not a project pivot.

- **(a)** the seasoned M0 forecast fails to beat the Aalen-Johansen benchmark on portfolio
  absolute error at 24 and 36 months, for both vintages. **Status: not yet assessed** — this is
  T9/T10's job, after M0 is fitted (T7). This pre-registration fixes the test; it does not
  pre-judge the result.
- **(b)** more than 5% of charge-offs cannot be dated under §2.2.
  **Status: assessed by T2, result below. Not fired.**
  - Undatable = charge-offs for which both of §2.2's evidence-based rules (settled →
    min(last payment, settlement-flag date); unsettled-but-paid → last payment) fail to produce
    a date, forcing the issue-date fallback. Measured: **2,241 of 269,360 charge-offs = 0.83%**,
    all of them unsettled charge-offs with no payment at all (zero settled charge-offs had both
    dates missing). 0.83% < 5%: **trigger (b) does not fire.**

## 2.4 G2, the macro framing

Ladder, all with CR2 (Bell-McCaffrey) standard errors, clustered by state, t(50) critical values
(planner decision P10):

- M1: national unemployment rate (UR);
- M2: state UR + state fixed effects;
- M3: M2 + calendar-quarter fixed effects;
- M5: M3 + state linear trends;
- M3 + state HPI growth (the "HPI rung"; LEAN-39 would drop this, LEAN-full keeps it);
- a 12-month-lead placebo.

**Precision note (printed before any fit, per the plan):** about 100-150 effective shocks exist
in the state-quarter panel, so a confidence interval running from 0 to "large" is a plausible,
non-pathological outcome — not evidence of a coding error if it occurs.

**"Estimated sensitivity"** requires all of:
- the M3 CI excludes 0;
- the M5 β and the HPI-rung β both lie within ±50% of the M3 β;
- the 12-month-lead placebo is insignificant at 5%.

Otherwise the label is **"not identified"**, and the stress test (§2.7/O4) is run at the CI
bounds of whichever model is being used, not at a point estimate.

**Confounds named now, before the fit sees them:** house-price recovery (2012-2018 national
upswing, correlated with falling UR); Lending Club's uneven state rollout (ND enters 2015, IA
leaves, gaps in ID/ME/NE/TN at various points); marketing-mix shifts over 2007-2018; uneven
within-grade credit deterioration across vintages.

## 2.5 Staging (at the 2019-03 snapshot)

- **Stage 3 proxy:** Default status, or "Late (31-120 days)" with ≥ 4 months since the last
  payment. Sensitivity run at 3 months.
- **Stage 2:** the remainder of "Late (31-120 days)" — the 30-days-past-due backstop.
- **Stage 1 or 2 by rule:** "In Grace Period" and "Late (16-30 days)" are not a backstop hit;
  they go through the PD-ratio rule below like every current loan.
- **PD-ratio SICR:** remaining-lifetime PD now (at current age a, current UR) ÷ the PD for the
  same horizon that would have been expected at origination (age a, UR at issue). Threshold
  swept from 1.5× to 4×; no single threshold is pre-committed as "the" answer — the sweep is the
  deliverable (O2).
- **Refreshed-FICO SICR:** a drop of ≥ X points in `last_fico_range_low` versus the origination
  FICO. X swept over {20, 40, 60}. Valid at the snapshot only; the pull is dated approximately
  2019-04, one month after the snapshot — a known, disclosed timing wrinkle, not an error.

## 2.6 EAD and LGD

- **EAD(t) = scheduled balance(t − k) + k months of accrued interest.**
  - Check: observed vs. expected curtailment among survivors (quantifies how much EAD(t) is
    biased by borrowers paying down faster or slower than the scheduled amortization implies).
- **LGD**, a mixture of two components:
  - `LGD_none` from non-settled 2007-2013 charge-offs (the mature, fully-resolved cohort).
  - `LGD_settle` from loans with `settlement_status` = COMPLETE, pooled across all vintages.
  - The settled share `p_settle` comes from 2016-2018 charge-offs, and is labelled a **lower
    bound**, because the settlement flag is still accruing for recent vintages.
  - Discounting assumes a 12-month recovery lag, with a sensitivity check at other lags.

## 2.7 Comparisons

- **V1:** out-of-cohort, 2007-2013 → 2014-2015 (not called "out-of-time" — it isn't).
- **V2 / A13 (calendar as-of backtest):** censor the fitting data at 2015-12 and predict
  2016-01 through 2019-03. The score band is the fixed origination-FICO binning (planner P4),
  so there is nothing to refit inside the window. Compare M0 against M2, and against
  M3 with period fixed effects frozen at the mean of the last 4 observed quarters. Realised UR
  is used throughout (this is a backtest of the model, not a forecast under assumed macro).
- **Every fitted model is compared against the Aalen-Johansen benchmark** (not 1−KM; see §2.1).
- **Compute commitments** (so a later reviewer can check the fit matches what was registered):
  - cause-specific binary logits — exact for discrete-time competing risks;
  - fitted as Poisson/binomial GLMs on cell counts, via `glum` with sparse fixed effects;
  - **grade**, not `sub_grade`, used inside the macro models (P4/P10 context);
  - cell counts as built by T3 at k=6: 237,711 cells for M0 (grade × term × vintage × FICO band
    × age × month) and 1,781,042 for the macro models (state instead of FICO band). The plan
    expected about 6M; the real counts are smaller, so the fits are cheaper.

### Scenario weights and paths (A11) — proposals, Farrell to confirm

**Weights** (already accepted by Farrell, 2026-06-16, planner decision P1, as the starting
point; the full weight sweep is reported separately and is not gated by this pre-registration):

| Scenario | Weight |
|---|---|
| Base | 40% |
| Upside | 30% |
| Adverse | 20% |
| Severe | 10% |

**Paths** — these are *proposed* shapes for the state-unemployment input to each scenario, not
yet chosen by Farrell. They are deliberately simple (piecewise-linear) so the shape can be
described in one sentence each. Only the **shape and magnitude** are proposed here; the actual
per-state numeric path is generated mechanically from each state's last-observed level plus the
stated national shock, at run time (T17), not invented ad hoc.

| Scenario | Shape (proposal) | Peak (proposal) |
|---|---|---|
| Base | Each state's last-observed unemployment rate (2019-03, from `data/raw/fred/<ST>UR.csv`), held flat for the full projection horizon. | n/a — no shock |
| Upside | National UR shock of **−0.5 pp**, phased in linearly over 12 months, held flat thereafter. DFAST has no upside scenario; this one is ours, and the weight sweep shows how much it matters. | −0.5 pp at month 12 |
| Adverse | **Fed DFAST 2019 adverse, as a shock:** national UR rises to +3.2 pp over the starting level at quarter 7, linearly, then eases to +2.5 pp by quarter 13 and is held there. (DFAST 2019 adverse: 3.8 % in 2018Q4, 7.0 % peak in 2020Q3, 6.3 % in 2022Q1.) | +3.2 pp at month 21 |
| Severe | **Fed DFAST 2019 severely adverse, as a shock:** national UR rises to +6.2 pp over the starting level at quarter 7, linearly, then eases to +4.8 pp by quarter 13 and is held there. (DFAST 2019 severely adverse: 3.8 % in 2018Q4, 10.0 % peak in 2020Q3, 8.6 % in 2022Q1.) | +6.2 pp at month 21 |

Caveats, stated now rather than discovered later:
- **Source (verified 2026-06-16, planner):** the adverse and severe paths are the Federal Reserve's 2019 supervisory scenarios (published 13 Feb 2019, so available before the 2019-03 snapshot: a bank modeller at that date could have used them), Tables 3.A and 4.A of https://www.federalreserve.gov/publications/2019-february-supervisory-scenarios.htm . The Fed's own baseline (3.6-4.1 %, near-flat) supports holding the base flat. They are applied as national shocks added to each state's 2019-03 level, the same transfer the §2.4 wording rule labels. The Fed states "The scenarios are not forecasts". Not used: the severe scenario's house-price path (about −26 %), because the engine is driven by unemployment only; the HPI rung is an identification check, not a scenario input. Do NOT enlarge the severe path toward 2020's actual move: that would be hindsight.
- The §2.4 identification verdict ("estimated" vs "not identified") decides whether the
  state-level sensitivity used to turn these national shocks into state-level loss uplifts is a
  fitted elasticity or a CI-bound range; either way the resulting stress number is labelled
  **"relative-shock elasticity transferred to a national shock"**, never a forecast (plan
  wording rule, work-order.md).
- If Severe's national shock (+6pp, reaching ~10-11% national UR from the 2019-03 base) implies
  any state path above roughly 14% UR, that state-month is flagged as outside the model's
  training range per the 2020-showpiece honesty rule (fable-judge.md §2.3), even though this is
  the main engine's scenario grid, not the 2020 freeze itself.

---

## §6 must-verify and manual items (status as of this draft)

| # | Item | Status |
|---|---|---|
| 1 | The A1 recovery-gap table that fixes k, and LC's charge-off convention (120-150 days past due) | **Gap table: verified-from-data** (results/k_evidence.md, k=6). **Convention: consistent but not verbatim:** a search of LendingClub's own pages reports "Default" at 121+ days past due and charge-off no later than 150 days (collections page, now redirected); LC's 2023 10-Q says personal loans are charged off at 120 days past due. The 2018 10-K text read did not state it. k=6 months after the last payment fits 120-150 days past due plus the lag before recoveries appear. Cite as "LendingClub charged off loans at about 120-150 days past due" with that caveat. |
| 2 | What `debt_settlement_flag_date` means relative to the default | **Verified-from-data, directionally only.** Among settled charge-offs with both dates present (month resolution), settle_flag_m is on/after last_pymnt_m in 88.3% of cases, median 8 months after — same direction as the adversary's day-level finding (26.5% have last_pymnt_d ≥ settlement_date), but not an exact replication (month granularity collapses day-level ties). See planner decisions.md, task T2. |
| 3 | The `last_credit_pull_d` timing used for the refreshed-FICO rule | **Unverified.** Out of scope for T1/T2; `last_credit_pull_d` is not yet loaded by `ecl.data.load_loans`. Deferred to A21/T8, which will need to add the column before it can check this. |
| 4 | LendingClub's redistribution terms | **Unverified** (no web access this session). Meanwhile the aggregates-only, no-raw-rows, no-cell-under-100 rule is already enforced in code (`ecl.publish.check_table`), so the project does not depend on this being resolved before it can proceed safely. |
| 5 | The FRED/BLS licence | **Partly verified** (planner, 2026-06-16, https://fred.stlouisfed.org/legal/): FRED labels each series as public domain (citation requested), copyrighted with citation required, or copyrighted with pre-approval; third-party proprietary content may not be redistributed. BLS unemployment is US government data; each series' FRED label still needs a one-line check. We redistribute no raw series (data/ is gitignored) and publish only derived aggregates with attribution. |
| 6 | The FHFA state HPI series IDs on FRED | **Unverified** (no web access this session). The 52 `<ST>STHPI.csv` files are pinned by hash (`data/raw/fred/fred_extra_sha256.txt`) and were supplied as-is; their correspondence to FRED's current official series IDs has not been independently re-checked. |
| 7 | The probability-weighting wording in IFRS 9 §5.5.17 | **Verified in substance, not verbatim** (planner, 2026-06-16): §5.5.17 requires ECL to reflect "(a) an unbiased and probability-weighted amount that is determined by evaluating a range of possible outcomes; (b) the time value of money; and (c) reasonable and supportable information that is available without undue cost or effort at the reporting date about past events, current conditions and forecasts of future economic conditions" (wording as reproduced by HMRC's Corporate Finance Manual CFM21890; the IFRS Foundation's own text is behind a subscription). Cite it as "IFRS 9 §5.5.17", not as a verbatim quote, until checked against an official copy. |
| 8 | Any OSFI IFRS 9 guideline cited | **Unverified** (no web access this session); none has been cited in any committed project text yet, so there is nothing currently at risk of being a wrong citation. |
| 9 | The scenario weights (example 40/30/20/10) and the scenario paths | **Weights: decided**, not an external verification — Farrell accepted 40/30/20/10 as the starting point on 2026-06-16 (planner P1); the weight sweep is reported separately. **Paths: proposed above, pending Farrell's confirmation or edit** — this is the open half of this item. |
| 10 | Commit `plans/preregistration.md` before A3 | **In progress.** This draft is the input to that commit; see the inbox question below. Model fitting (A3/T6) is blocked until it is committed. |
| 11 | Enable GitHub Pages | **Not done.** Not blocking for T5/A3; needed before T21 (the demo page) publishes. Flagging now so it isn't missed later. |
| 12 | Approve LEAN-39 vs LEAN-full before A5 | **Done.** Farrell approved LEAN-full on 2026-06-16 (planner decision P1), which keeps the HPI rung (§2.4) and A21 refreshed-FICO (§2.5) in scope. |

---

## Decisions

- **Scenario weights are Farrell's 2026-06-16 decision (P1), carried into the pre-registration
  unchanged; scenario paths are a new proposal, not yet Farrell's decision.**
  Why: the work order gives weights as already-approved but is explicit that paths ("say these
  are proposals") still need Farrell's sign-off. Treating weights as settled and paths as open
  matches that split exactly, rather than either re-opening the weights or silently deciding the
  paths myself.
  Rejected: inventing a path and presenting it as settled alongside the weights — would quietly
  smuggle a real modelling choice (recession magnitude and shape) past the one person the plan
  says must choose it.

- **Proposed path magnitudes (−0.5 / +3.0 / +6.0 pp) are loosely anchored to 2001 and 2008-09 US
  recession scale, not to any specific regulatory scenario.**
  Why: no web access this session to pull a specific CCAR/OSFI severity band (must-verify item
  7), and the plan's wording rule requires any such citation to be checked, not assumed. Using
  rough historical magnitudes as a labelled starting proposal is honest about what it is and
  gives Farrell something concrete to react to instead of a blank field.
  Rejected: leaving the paths as a placeholder formula with no numbers — less useful for Farrell
  to react to, and the plan explicitly asks for "a proposed scenario path ... peak and shape
  stated", not just a parametrisation.
  Rejected: looking up a specific named regulatory scenario (e.g., Fed's 2020 severely-adverse)
  and citing it as the basis — would be citing something unverified as if it were verified,
  which the must-verify list exists precisely to prevent.

- **Did not attempt to resolve D9 trigger (a) in this draft.**
  Why: trigger (a) depends on comparing the fitted M0 against the Aalen-Johansen benchmark
  (T9/T10), which cannot run before this pre-registration is committed — fitting M0 before the
  gate opens is exactly what `ecl.gate.require_preregistered` exists to prevent. The draft states
  the test precisely and marks trigger (a) "not yet assessed", rather than guessing an outcome.
  Rejected: waiting to write this draft until trigger (a) could be assessed — that would require
  fitting a model first, which is the gate this very file is meant to open.

- **12 must-verify items table merges the "scenario weights" Verify-list bullet (§6) with the
  "choose the scenario weights and paths" Manual-list bullet, since they are the same underlying
  open question (paths) attached to an already-closed one (weights).**
  Why: counted literally, §6 lists 9 Verify bullets + 4 Manual bullets = 13; merging the two
  weights/paths bullets (they're about the same topic) gives the 12 the task description names,
  and avoids a misleading duplicate row that would make it look like two separate open items
  when there is really one (the paths).
  Rejected: reporting 13 rows and ignoring the task's stated count of 12 — rejected because the
  merge has a real rationale (same topic) rather than being an arbitrary drop to hit a number.

## Inbox

Pre-registration ready: review `results/preregistration-draft.md` in
`D:/Projects/hq-factory-worktrees/ifrs9`. If you agree, copy it to `plans/preregistration.md`
and commit it there (`git add plans/preregistration.md && git commit -m 'pre-registration'`),
then requeue T5. Model fitting (A3/T6) waits for this.

If anything should change first: the most likely candidates are (1) the three proposed scenario
paths in §2.7 (magnitudes/shapes are this worker's proposal, not yet checked against any named
regulatory scenario), and (2) whether you want the OSFI/IFRS 9 §5.5.17 citations looked up
before committing, or left unverified with the caveat as drafted.
