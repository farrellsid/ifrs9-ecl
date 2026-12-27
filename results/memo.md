# Memo: IFRS 9 expected-credit-loss engine on 2.26M Lending Club loans

Prepared 2026-06-28. Audience: a credit-risk reviewer who did not see the project being built.
Every number below has a `results/experiments.csv` run id; every judgement call has a
one-line reason. Tier: **LEAN-full** (registered). All figures are US unsecured consumer credit, illustrative, not bookable,
aggregated at or above 100 loans.

## 1. What was pre-registered

`plans/preregistration.md`, committed before any model was fitted. This is enforced in code by
`ecl.gate.require_preregistered` and by a test that scans the code for it, not just a norm. It fixed,
in advance of seeing the fitted result:

- **k = 6** (the default-dating lag, months from last payment to the dated default), with k=5
  kept as the one pre-named sensitivity value, not a retry (`results/k_evidence.md`;
  `k_chosen` [run:r001], `undatable_chargeoff_share` 0.83% < the 5% D9(b) trigger [run:r002]).
- **G1, the PD spine test** (§2.1): for the 36-month 2014 and 2015 vintages, estimate the
  vintage effect from loan ages 1-12 only, predict cumulative default at 24m/36m, and require
  portfolio |pred-obs| ≤ 1.0pp at both horizons for both vintages, plus grade A-D obs/exp in
  [0.85, 1.15]. E-G reported, not part of the pass bar.
- **D9's two switch triggers** (§2.3), and only these two: (a) the seasoned M0 forecast loses
  to the Aalen-Johansen benchmark at every one of the 4 checkpoints; (b) more than 5% of
  charge-offs are undatable under the §2.2 rule. Failing G1's own tolerance is explicitly *not*
  a trigger — it produces a disclosed overlay instead.
- **G2, the macro-identification ladder** (§2.4): six rungs (M1 national UR, M2 state UR +
  state FE, M3 + calendar-quarter FE, M5 + state trends, M3+HPI, a 12-month-lead placebo), all
  with CR2 standard errors and t(50) critical values, and a four-part rule for when the
  state-unemployment effect counts as "estimated" versus "not identified." A precision note
  (about 100-150 independent state-level shocks exist in the whole 2007-2019 window) was
  printed *before* the first coefficient was computed, so a CI running from 0 to "large" was
  declared in advance not to be evidence of a bug.
- **Staging at the 2019-03 snapshot** (§2.5): a 30-days-past-due backstop, a PD-ratio SICR test
  swept 1.5x-4x, and a refreshed-FICO SICR test swept at 20/40/60-point drops.
- **EAD and LGD** (§2.6): EAD(t) = scheduled balance(t-k) + k months of accrued interest; LGD a
  regime-weighted mixture of non-settled 2007-13 charge-offs and COMPLETE-settlement charge-offs,
  with the settled share labelled a lower bound.
- **Comparisons** (§2.7): V1 out-of-cohort (2007-13 → 2014-15); A13 the calendar as-of backtest
  (censor at 2015-12, predict 2016-19 under realised UR); every fitted model benchmarked against
  Aalen-Johansen, never 1-KM.
- **Scenario weights** 40/30/20/10 base/upside/adverse/severe (registered), with the
  weight sweep reported alongside, not substituted for it.
- A **separate** pre-registration addendum (`plans/prereg-2020.md`) froze the model's own
  2020 predictions and committed them before the 2020 outcome file was opened, gated by
  `ecl.gate.require_frozen_2020`.

## 2. Results of the pre-registered checks, with run ids

### G1 — the PD spine (§2.1)

| | k=6 (registered) | k=5 (sensitivity) |
|---|---|---|
| Portfolio bar (≤1.0pp, 24m & 36m, both vintages) | **PASS** — 0.13 / 0.69 / 0.51 / 0.60pp [run:r032-r035] | **FAIL** — 2014/36m = 1.10pp [run:r039] |
| Grade A-D bar ([0.85,1.15]) | **FAIL** — grade A, 2014, 36m, obs/exp 1.158 | **FAIL** — same cell, worse, obs/exp 1.212 |
| `g1_pass` | **0** [run:r036] | **0** [run:r042] |
| `m0_beats_aj` (D9 trigger a) | **1 — not fired** [run:r037] | **1 — not fired** [run:r043] |

M0 beats the Aalen-Johansen benchmark by a wide margin at every checkpoint it is compared
against (M0 error 0.13-0.69pp vs. AJ-naive error 2.31-4.60pp at k=6), so trigger (a) — which
needs M0 to lose at *all four* checkpoints — is nowhere close to firing. G1 itself fails, but
only on one grade-level cell (grade A, 2014 vintage, 36 months), and failing G1's own tolerance
is pre-registered as *not* a D9 trigger. Per §2.1's own rule, the project continues as a **"PD
spine with a documented overlay"**: a +0.6 to +0.7pp additive add-on to the 36-month cumulative
default forecast for grade A, 2014/2015 vintages, sized directly from the obs-minus-pred gap
(`results/g1-review.md`). No overlay is folded into the registered ECL numbers below — §2.1 asks
for it to be quantified and disclosed, not silently applied.

D9's other trigger, (b), was assessed earlier and also did not fire: 0.83% of charge-offs are
undatable under §2.2, against a 5% bar [run:r002].

The k=5 sensitivity is uniformly worse than k=6 on every metric (A17), which is itself a small
piece of evidence that the registered k is the right one, not an artefact that happened to pass.

### G2 — the macro-identification ladder (§2.4)

| rung | beta_ur | CR2 se | 95% CI | verdict component |
|---|---|---|---|---|
| M1 (national UR) | -0.1204 | 0.0114 | [-0.1432, -0.0976] | period-confounded reference only; sign is backwards |
| M2 (state UR + state FE) | +0.0163 | 0.0143 | [-0.0124, +0.0450] | reference |
| **M3** (+ calendar FE) | **+0.0349** | 0.0192 | **[-0.0036, +0.0734]** | CI must exclude 0 — fails |
| M5 (+ state trends) | +0.0942 | 0.0164 | [+0.0611, +0.1272] | must be within ±50% of M3 — fails (170% off) |
| M3+HPI | +0.0389 | 0.0154 | [+0.0080, +0.0697] | within ±50% of M3 — passes (11% off) |
| placebo (12m lead) | +0.0458 | 0.0189 | [+0.0078, +0.0838] | must be insignificant at 5% — fails (p=0.019) |

**Verdict: "not identified"** [run:r062]. Three of the four pre-registered sub-tests fail (M3's
own CI covers zero, M5 is 170% off M3, and the forward-looking placebo — which should see
nothing if the ladder is really isolating unemployment's effect on existing loans — is itself
significant). Per §2.4, this is a pre-registered *outcome*, not a failure: the stress test below
is run at M3's CI bounds, not at its point estimate.

**Confounds named in the plan before the fit, and still live after it:** the 2012-2018 national
house-price recovery (the HPI rung's own coefficient, -0.0105 per point of 4-quarter HPI growth,
shows some of M3's signal is shared with house prices); Lending Club's uneven state rollout (ND
enters 2015, IA excluded from the panel entirely, gaps in ID/ME/NE/TN); marketing-mix shifts
over 11 years of origination; and uneven within-grade deterioration (the grade-E
36-month charge-off finding that motivated G1, 23.3%→32.8% across vintages, is a composition shift inside
a variable the ladder controls for, not outside it). None of these is resolved — the ladder
cannot tell them apart from a genuine unemployment effect at ~50 state clusters and
100-150 independent shocks, which is exactly what the pre-registered precision note said before
the fit ran.

**The as-of backtest (A13, §2.7) independently points the same way.** Fit on data through
2015-12, predicted forward on realised unemployment for 13 quarters (2016-01 to 2019-03): the
no-macro spine M0 has the *lowest* mean absolute error (0.155pp [run:r063]), ahead of the
state-UR model M2 (0.225pp [run:r064]) and the calendar-FE model M3 (0.345pp [run:r065]). Adding
macro information that the ladder itself says is not identified does not help a forward
forecast — it makes it worse. All three models underpredict 2019Q1 sharply (M0 misses by
0.593pp, M3 by 0.954pp) — a quarter every model missed in the same direction, worth watching in
any live use of this spine.

## 3. The reserve itself (A10/A11/A12)

Book at 2019-03: 912,609 loans, $14,591,904,925 originally lent.

- 12-month ECL on the performing book: **$1,052,101,748** [run:r066] (baseline).
- Lifetime ECL on the performing book: **$1,755,699,835** [run:r067] — **1.67x** the 12-month
  figure [run:r068]. This ratio is O2's headline: moving from a 12-month to a lifetime view of
  the same book raises the reserve by about two-thirds on its own, with no change in economic
  assumptions.
- Reserve as staged (headline: PD-ratio ≥ 2.0x, refreshed-FICO drop ≥ 40 points, stage 3 at 4+
  months): **$1,197,208,596**, or **$82.05 per $1,000 lent** [run:r069, r070].
- Share of that reserve that exists only because of the "has risk increased significantly"
  (SICR) judgement: **8.05%** [run:r071] — about 6.8pp of that from refreshed FICO and the rest,
  1.29pp, from the 30-DPD backstop [run:r073]; the macro PD-ratio rule contributes zero (next
  bullet).
- **The PD-ratio SICR rule alone stages up zero loans, at every threshold from 1.5x to 4x**
  [run:r072-r083, all identical]. This is **guaranteed by construction, not an empirical
  finding that happened to come out this way**: M0 carries no macro term at all, so there is no
  channel through which a borrower's modelled risk can move between origination and 2019-03 on
  this test — state unemployment is the only input that can differ between the two readings, and
  it fell in almost every state over that window (median -0.4pp), while the smallest threshold
  (1.5x) needs about an 11.6pp *rise*. An application-data-only PD model was never going to stage
  anyone up on this rule; the zero is the design, not a surprising result of it.
- **The refreshed-FICO rule is the only part of the engine that can see a borrower deteriorate
  after origination**, and it carries essentially the whole real SICR signal: a 40-point drop
  moves 8.05% of the reserve [run:r087]; a 20-point drop moves 13.79% [run:r085]; a 60-point drop
  moves 4.95% [run:r089]. This is the real-world answer to the plan's §5 bullet 2 — not the
  null, because A21 (refreshed FICO) was in scope for LEAN-full.
- **Scenarios (A11), 40/30/20/10 weighting:** probability-weighted ECL **$1,209,724,067**
  [run:r092]; base-only $1,197,208,596, downside-only (adverse) $1,236,146,203. The weight sweep
  shows this moves from $1,204.9M (base-heavy 60/20/15/5) to $1,234.8M (downside-heavy
  20/10/40/30) [run:r101-r105] — a $30M range (about 2.5% of the base figure) from committee
  choice of weights alone, with the registered 40/30/20/10 weighting landing toward the low end
  of that range (about 16% of the way up from the bottom, not the middle).
- **Stress (A12), severe vs. base:** **+6.41% at M3's point estimate, range [-0.63%, +13.99%]**
  at M3's CR2 bounds [run:r106-r108] — because G2 says the macro link is not identified, the
  *range* is the primary result here, not the point estimate. The period-confounded references
  (M1: -18.8%, M2: +2.9%) are shown only as that — period-confounded references, not as upper
  bounds (M1 in particular sits below the CR2 range entirely) and never as substitutes. No state's
  implied unemployment crosses the ~14% training-range ceiling even at the severe scenario's
  peak.

## 4. The 2020 result

Frozen model: fitted on data to March 2019; its 2020 predictions were committed
(`frozen/predictions_2020.parquet`, `plans/prereg-2020.md`) *before* the
2020 outcome file was opened, enforced by `ecl.gate.require_frozen_2020` and a test that scans the code to confirm
the predicting code never touches the outcome file. Only the 2020 test step (`ecl.y2020`) opens
`data/raw/lc2020/Loan_status_2007-2020Q3.gzip`, on the 912,569-loan population matched by id.

`plans/prereg-2020.md` registers "distress" as 30+ days past due, Default, or Charged Off **or
in an active hardship plan** — that is the registered primary outcome, led with below. The
hardship-excluded ("strict") reading is a real, disclosed number but a departure from what was
actually registered, shown second for that reason. (That plan file's header still reads
"(draft)... Not committed", left over from before it was committed. It was in fact committed
before the 2020 outcome was read, and it is kept exactly as committed, so the stale header stays;
its SHA-256 and commit date are in the README.)

- **Predicted** cumulative default through Sep-2020 (18 months out from the Mar-2019 snapshot;
  the frozen model's own, unshifted expectation): **16.30%** [run:r120].
- **Observed, registered definition**, by the 2020 file's own Dec-2020 snapshot (30+ days late,
  Default, Charged Off, or an active hardship plan): **17.60%** [run:r218].
- **Gap (registered): +1.30pp** [run:r219] — on the definition actually registered, the frozen
  model slightly **under**-predicted 2020 distress.
- **Observed, strict definition** (hardship plans excluded — a departure from the registered
  outcome): **10.46%** [run:r121], giving **gap: -5.84pp** [run:r123], an **over**-prediction —
  the opposite sign from the registered result. Both readings are consistent with the public
  record that US consumer delinquencies *fell* in 2020 despite record unemployment, commonly
  attributed to CARES-Act forbearance and lender hardship plans (consistent with, not confirmed
  against, Jagtiani/Lemieux/Goldstein, Philadelphia Fed WP 23-26, which uses Lending Club data
  specifically but whose own delinquency finding was not independently re-verified here).
- **Reserve the frozen model demanded at Sep-2020: $772,633,142** [run:r122], down from
  **$1,196,806,220** at the 2019-03 baseline on the identical population [run:r113]. The fall is
  the book aging (amortising balances, shrinking remaining lifetime on each surviving loan) plus
  ordinary runoff — explicitly **not** a forward-looking economic adjustment, since the base
  (`staging_only`) series carries no macro term in its hazard at all. (Staging is re-evaluated
  monthly against that month's real unemployment through the §2.5 PD-ratio test, but a loan
  moved to Stage 2 is still *priced* off the unshifted, origination-based M0 curve — staging
  changes the horizon priced over, not which PD curve prices it.)
- **Disclosure twin, engine vs. TD/CIBC** (different loans, different currencies — compare the
  shape, not the size; TD and CIBC report in Canadian dollars, the engine in US dollars):
  staging alone is **8.05%** of this engine's reserve [run:r124] — or **8.75%** computed on TD's
  own basis (the increment over the 12-month-only reserve, not over the staged total)
  [run:r124] — vs. TD's disclosed **C$2,018M** (**+31%** lifetime-staging increment on its
  12-month-only base, our calculation) and CIBC's **C$743M** lower without staging; weighting
  alone moves the engine's reserve by **1.03%** vs. TD's +4.0% and CIBC's **C$204M** lower; the
  adverse scenario moves it by **2.18%** vs. CIBC's **C$938M** higher. The engine's own macro
  channel contributes essentially none of this — the PD-ratio SICR rule is guaranteed by
  construction (no macro term in the hazard) to stage up zero loans under realised 2019-03
  moves — so its numbers are structurally smaller and come from a different source (30-DPD
  backstop + refreshed FICO) than the banks' much larger book-wide figures.
- **22 states** recorded unemployment above the model's ~14% training-range ceiling at some
  point in Jan-Sep 2020 (`plans/prereg-2020.md`). The model's number there is flagged, not
  suppressed or extrapolated around.

**Honesty labels used throughout this result** (§2.3, carried verbatim into
`ecl.y2020`, `ecl.predict2020`, `ecl.report`, and `docs/assets/honesty_labels.json`):
"Frozen model, fitted on data to March 2019 — the 2020 outcome was already public; this is a
test, not a forecast made at the time." "A loan whose outcome is unknown had not arrived by the
snapshot, not 'never came.'" "Unemployment above about 14% is outside the model's training
range." "US unsecured personal loans — bank figures are different loans: compare the shape, not
the size." "Aggregates only; no cell under 100 loans." "Illustrative; not a bookable reserve."

## 5. Who decides what in a bank (and what this project is, against that map)

This project builds the kind of model a bank's **modelling function** would propose — a
competing-risk hazard spine, a macro ladder, a staging rule, a scenario grid — along with the
evidence that normally accompanies a model submission: the pre-registered test it would be
judged against, chosen before the result was seen, and a disclosed record of every default kept
or alternative rejected.

What it is *not*, and does not claim to be, is the bank's own three further stages:

- **Independent model validation** would re-derive or challenge these choices from the outside:
  check whether k=6 is really the right dating lag rather than taking the recovery-gap rule at
  face value, re-run G1 and G2 on a hold-out the modelling team never saw, stress-test the
  macro-identification claim with its own specifications, and decide whether the grade-A G1
  failure needs a bigger overlay than the one proposed here. This project supplies the inputs a
  validation team would need (the pre-registration, the k sensitivity, the as-of backtest,
  every rejected alternative) but does not play the validator's adversarial role itself — the
  same team wrote the test and ran it.
- **Finance** would decide how this reserve actually books against capital, how it reconciles
  quarter to quarter (the CORE tier's allowance-bridge item, A14-A16, is out of scope here —
  LEAN-full stops short of it), and whether the grade-A PD overlay recommended in §2 of this
  memo is the one that actually gets taken.
- **The audit committee / board** would be the body that accepts "not identified" as a verdict
  rather than demanding a tighter number, approves the scenario weights as a *starting point*
  (which is explicitly all my 40/30/20/10 choice claims to be — the weight sweep exists so
  the committee can see how much that choice matters), and signs off on publishing a frozen
  model's 2020 under-prediction (registered definition) alongside its over-prediction (the
  strict, unregistered one), rather than only one of the two.

The project's own discipline — pre-registration committed before any fit, the 2020 freeze
committed before any outcome was read, checks enforced in code rather than by promise — is a
*substitute* for having those three functions physically present, not equivalent to it. A real
deployment needs all three; what is demonstrated here is that a single analyst can still hold
themselves to validation-grade discipline without them, and show their work doing it.

## 6. Canada transfer note

**What carries over to a Canadian retail-lending context (e.g., under OSFI's IFRS 9 guidance):**

- The methodology is portable wholesale: competing-risk cause-specific hazards for default vs.
  prepayment, EAD built from scheduled amortization plus a recovery lag, a regime-weighted LGD
  mixture, a PD-ratio SICR test defined exactly as IFRS 9 intends it (lifetime PD now vs.
  lifetime PD expected at origination for the same horizon), and a probability-weighted scenario
  ECL per IFRS 9 §5.5.17. None of this is US-specific machinery.
- The *finding* that an application-data-only PD-ratio SICR rule produces a near-zero signal,
  and that refreshed credit-bureau data is what actually carries the signal, is a structural
  point about model design, not about Lending Club: any bank whose SICR test runs only on
  origination-time features and a macro variable should expect the same failure mode, and should
  expect refreshed bureau scores (or payment behaviour) to be what rescues it.
- The discipline — pre-register before fitting, freeze before reading an outcome, report a null
  result as a result — transfers completely and is the part of this project most worth taking
  into a bank's own model-risk process.
- The "not identified" macro verdict and its precision-note argument (about 100-150 independent
  shocks is what ~50 state-level unemployment series over 12 years actually contain) generalizes
  as a *caution*: a Canadian macro-sensitivity model using 10 provinces and a shorter available
  history would have even fewer independent shocks to identify from, not more.

**What does not carry over, and must not be read as if it did:**

- The specific coefficients (beta_ur, LGD_none/LGD_settle, k=6, the AJ benchmark levels) are
  estimated on US unsecured consumer instalment loans, Lending Club's own underwriting and
  2007-2018 vintage mix, and US state unemployment series. None of them is a Canadian number,
  and none should be quoted as if it were.
- Lending Club's charge-off convention (~120-150 days past due, per the must-verify note in
  `plans/preregistration.md` §6 item 1), its grade/sub-grade system, and its settlement-flag
  mechanics are platform-specific; a Canadian bank's own charge-off and hardship-plan rules would
  need their own k-equivalent derived the same way, not borrowed.
- The scenario paths used here are the Fed's 2019 DFAST adverse/severely-adverse scenarios
  applied as a *national UR shock*, not OSFI's own stress scenarios; a Canadian application
  would need OSFI/Canadian-regulator scenario paths, not a relabelled US one.
- The 2020 disclosure twin's TD and CIBC comparators are *shape-only* references for a reason
  that is stated on every page they appear: those banks' books are mostly mortgages and credit
  cards, multiples the size, with behavioural/bureau data this engine does not have. The
  dollar-for-dollar sizes are not comparable, by construction, and the memo above says so at
  every comparison point rather than once at the top.

## 4a. What a later review found, and what the v2 diagnosis tested

After the project was finished, I had it reviewed by four AI review agents: an IFRS 9
model-validation read, a claim audit checking roughly 230 numbers, and two plain-language
reads. Verdict: the process holds up
(pre-registration enforced in code, the 2020 freeze committed before outcomes, "not identified"
reported as a result rather than forced to a number, a full run ledger) — but **the 2020 result
did not hold up exactly as first written**, and the project's own summary got its direction wrong
in one place.

- **Writing fixes** (17 numeric/directional mismatches, the registered-outcome lead order, masking
  small sub-counts inside otherwise-floor-cleared cells): fixed afterwards across
  README, this memo, `results/summary.md`, `results/y2020.md`, `docs/HOW-IT-WORKS.md` and the demo.
  Not revisited by the diagnosis below.
- **Four analysis findings needed an actual rerun to check, not just a reread**: C1 (the 2020
  file's own clock is effectively May/Jun-2020 for most "Current" loans, not Dec-2020 — confirmed,
  `results/v2/postfreeze.md` §(a)); C2 (the model over-predicts pre-COVID too, by roughly
  1.6-1.8x, uniformly across grades and vintages — confirmed below); C3 (G1 and A13 never test
  the 2017/2018 vintages, 78.15% of the open book by count [run:r217] — confirmed below); and
  **C4**, the likely root cause: `ecl.exits.exit_table` caps every charge-off whose k-dated
  default month falls *after* the snapshot *at* the snapshot month instead of leaving it censored,
  piling defaults into Mar-2019 alone.

I then built and ran a diagnostic refit (`ecl/v2.py`) to check C4 specifically: identical spec,
identical k=6, identical training window to the real, frozen v1 fit — the only change is
`ecl.exits.exit_table(..., default_after_snapshot="censor")` in place of v1's `"cap"`.
**This refit is not blind**: it was built and run after the reviewers had already seen the 2020
mismatch and proposed the cause, which is the opposite of how v1's frozen prediction was built
(committed before the outcome was read). It cannot stand in for a second frozen prediction, and
it changes none of the committed numbers in §§1-4 above — it is a diagnosis laid beside them, not
a correction of them.

**What the diagnosis found** (`results/v2.md`; full detail in `results/v2/*.{md,json}`; run ids
r172-r217):

- **C4 confirmed and quantified**: 13,689 charge-offs are recategorised from a dated default at
  the snapshot (v1) to censored (v2) [run:r172-r173] — exactly the excess seen in 2019Q1's observed
  default count (34,673 under "cap" vs. a steady ~19-20k/quarter run rate through 2018; 20,984
  under "censor", back in line [run:r063 vs. r184]).
- The fix closes **59-64%** of the 2020 over-prediction at every one of the four aligned
  checkpoints tested (e.g. Sep-2020: -6.38pp → -2.30pp [run:r213/r215]), and fully explains the
  one anomalous A13 quarter — the backtest's "without 2019Q1" error is byte-identical between v1
  and v2 (-0.1139pp [run:r214/r216]) — but changes **nothing** about the -0.114pp uniform
  under-prediction present in every other calendar quarter of the 2016-2019 backtest. That is a
  separate, pre-existing miscalibration C4 never touched.
- It closes pre-COVID grade-level over-prediction by a similar **65-70%** but leaves a residual
  that grows with credit risk: grade A is nearly closed (-1.84pp → -0.55pp) while grade G is still
  overstated by **10.58pp** after the fix (`results/v2/postfreeze.md` §(b)) — **C2 confirmed**,
  the fix is genuine but partial.
- It helps the vintages that are 78.15% of the open book (2017/2018) far more than the two
  vintages (2014/2015, 6.36% of the book) G1 actually tests [run:r217] — **C3 confirmed**: a
  reviewer using G1 alone to judge "is the spine fixed?" would see a much smaller improvement
  (2015's gap falls only 28%) than the book as a whole experiences.
- The diagnostic headline reserve under "censor" is **$897,186,532** [run:r207], 25.1% below v1's
  registered **$1,197,208,596** [run:r069] — but this is the diagnostic refit's own number, a
  same-spec-different-cells side calculation, not a replacement for the frozen figure reported in
  §3.
- It leaves the registered-outcome (hardship-inclusive) 2020 result untouched: that is an
  outcome-*measurement* question (which loan statuses count as "distress"), not a hazard-dating
  one, so C4's fix was never going to move it.

**What is still unexplained after the diagnosis**: a grade-graded residual over-prediction
(worst in the riskiest, thinnest grades, F and G); the uniform -0.114pp A13 under-prediction
present in every non-2019Q1 quarter of the 2016-2019 backtest; and, pointing the opposite
direction, the registered 2020 outcome's own **+1.30pp under-prediction** [run:r219] — the exact
opposite sign from the over-prediction C2 and C4 describe. None of these three has a diagnosed
cause. `results/v2.md` §4 and this memo flag them as open; see the
open questions in `results/summary.md`.

## Appendix: must-verify items still open

Per `plans/preregistration.md` §6: items 3 (`last_credit_pull_d` timing for the refreshed-FICO
rule), 4 (Lending Club's redistribution terms — mitigated in code by the aggregates-only
publish check regardless), 6 (FHFA HPI series IDs on FRED), and 8 (any OSFI guideline citation,
none has been made) remain unverified. None of them is load-bearing for a number reported above;
they are flagged here so a future reviewer does not have to re-discover that they were never
closed.
