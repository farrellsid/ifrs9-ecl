# Summary — one page

IFRS 9 ECL engine on 2.26M Lending Club loans (2007-2018, snapshot 2019-03). LEAN-full tier.
Every figure below has a run id in `results/experiments.csv`; full detail in `results/memo.md`,
technical detail in `docs/HOW-IT-WORKS.md`. Illustrative, not bookable; US unsecured consumer
loans; aggregates only, no cell under 100 loans.

## Every number, with its run id

| # | Metric | Value | Run id |
|---|---|---|---|
| 1 | k (dating lag, months) | 6 (sensitivity: 5) | r001 |
| 2 | Undatable charge-off share (D9 trigger b) | 0.83% (bar 5%, not fired) | r002 |
| 3 | AJ vs. 1-KM gap, grade C, 36m | 7.75pp | r015 |
| 4 | G1 pass, k=6 | fail (one grade-A cell only) | r036 |
| 5 | D9 trigger (a), k=6 | not fired (M0 beats AJ at all 4 checkpoints) | r037 |
| 6 | G1 pass, k=5 (sensitivity) | fail (portfolio + grade) | r042 |
| 7 | D9 trigger (a), k=5 | not fired | r043 |
| 8 | M3 beta_ur (log-odds per pp UR) | +0.0349, CI [-0.0036, +0.0734] | r044-r059 (ladder) |
| 9 | G2 verdict | not identified | r062 |
| 10 | A13 backtest, mean abs err: M0 / M2 / M3 | 0.155 / 0.225 / 0.345 pp | r063 / r064 / r065 |
| 11 | 12-month ECL (performing book) | $1,052,101,748 | r066 |
| 12 | Lifetime ECL (performing book) | $1,755,699,835 | r067 |
| 13 | Lifetime / 12-month ratio (O2) | 1.67x | r068 |
| 14 | Reserve as staged (headline) | $1,197,208,596 ($82.05/$1,000 lent) | r069 / r070 |
| 15 | SICR share of reserve (headline) | 8.05% (6.8pp FICO + 1.29pp backstop + 0 macro) | r071 / r073 |
| 16 | PD-ratio SICR rule alone, every threshold 1.5x-4x | 0 loans staged up (guaranteed by construction) | r072-r083 |
| 17 | Refreshed-FICO SICR alone, 20/40/60-pt drop | 13.79% / 8.05% / 4.95% of reserve | r085/r087/r089 |
| 18 | Stage-3-at-3-months sensitivity | reserve → $1,248,323,776 | r090 |
| 19 | Weighted ECL (40/30/20/10) | $1,209,724,067 | r092 |
| 20 | Non-linearity gap (weighted vs. weighted-path) | $347,500 | r100 |
| 21 | Weight sweep range | $1,204.9M – $1,234.8M | r101-r105 |
| 22 | Stress uplift, severe vs. base, M3 point / CR2 range | +6.41% / [-0.63%, +13.99%] | r106-r108 |
| 23 | LGD mixture | 0.9162 (LGD_none 0.9245, LGD_settle 0.6914, p_settle 3.52%) | results/lgd_fit.json |
| 24 | Curtailment ratio (observed/expected) | 0.9943 | results/lgd_fit.json |
| 25 | 2020: predicted cumulative default, snapshot→Sep-2020 (18 months out) | 16.30% | r120 |
| 26 | 2020: observed distress, registered definition (hardship plans counted) | 17.60% | r218 |
| 27 | 2020: gap, registered (observed − predicted) | +1.30pp (under-prediction) | r219 |
| 26b | 2020: observed distress, strict definition (departure from the registered outcome) | 10.46% | r121 |
| 27b | 2020: gap, strict (observed − predicted) | -5.84pp (over-prediction) | r123 |
| 28 | 2020: reserve demanded, Sep-2020 vs. Mar-2019 baseline | $772.6M vs. $1,196.8M | r122 / r113 |
| 29 | 2020: disclosure-twin, staging share vs. TD/CIBC (C$) | 8.05% (8.75% on TD's basis) vs. TD +31%, CIBC -C$743M | r124 |
| 30 | States above 14% training-range ceiling, Jan-Sep 2020 | 22 | plans/prereg-2020.md |
| 31 | v2 diagnosis: charge-offs recategorised by the censor-mode fix (C4) | 13,689 (k=6, full population) | r172-r173 |
| 32 | v2 diagnosis: aligned 2020 gap at Sep-2020, v1 "cap" vs. v2 "censor" | -6.38pp → -2.30pp (59-64% closed at all 4 checkpoints) | r213 / r215 |
| 33 | v2 diagnosis: pre-COVID 12m-default gap, grade A / grade G, v1 vs. v2 | -1.84→-0.55pp / -16.05→-10.58pp | results/v2/postfreeze.md |
| 34 | v2 diagnosis: headline reserve, v1 (frozen, registered) vs. v2 (refit, diagnostic only) | $1,197.2M vs. $897.2M (-25.1%) | r069 / r207 |
| 35 | v2 diagnosis: A13 error excl. 2019Q1, v1 vs. v2 (confirms fix is confined to one quarter) | -0.1139pp both (byte-identical) | r214 / r216 |
| 36 | v2 diagnosis: open-book share in 2017/18 vintages G1/A13 never test (C3) | 78.15% | r217 |

## What a later review found

Four AI review agents read the finished project (an IFRS 9 model-validation read, a claim
audit, and two plain-language reads). The process held up, but the 2020 result did not hold up
exactly as first written. I then fixed 17 wording mismatches and put the registered 2020
outcome first (reflected above). Four analysis findings (C1-C4) needed a rerun to check:
a diagnostic refit (`ecl/v2.py`, same spec, same k=6, built and run *after* the mismatch was
already known — **not blind**, not a second frozen prediction) confirmed a real dating artifact
(C4, row 31): charge-offs whose k-dated default month fell after the snapshot were being dated
*at* the snapshot instead of staying censored. Fixing it (rows 32-36) closes 59-70% of the
2020/pre-COVID over-prediction at every checkpoint tested, but leaves a grade-graded residual
(worst in F/G) and does nothing to a separate, uniform -0.114pp A13 under-prediction present in
every other quarter — nor to the registered 2020 outcome's own +1.30pp *under*-prediction (row
26-27), the opposite sign. None of rows 1-30 above is changed by this: v2 is a diagnosis laid
beside the committed, frozen result, not a replacement for it. Full account: `results/v2.md`,
`results/memo.md` §4a.

## Open questions

1. **The grade-A overlay (§2.1).** G1 fails only on grade A, 2014 vintage, 36 months (obs/exp
   1.158 at k=6); 2015 passes (0.894/0.993). `results/g1-review.md` recommends a disclosed +0.6
   to +0.7pp additive add-on covering both the 2014 and 2015 vintages' 36-month forecast, but
   I have not applied it to the headline ECL numbers. A bank would usually carry this as a
   disclosed management overlay, and that is how it stands here.
2. **Scenario path provenance.** The adverse/severe UR paths are the Fed's Feb-2019 DFAST
   scenarios relabelled as national shocks (`plans/preregistration.md` §2.7). They were
   available before the 2019-03 snapshot, but they are not an OSFI scenario and not a shape I
   designed. They are not a regulator-endorsed path for this book.
3. **Must-verify items left open** (§6 of `plans/preregistration.md`): `last_credit_pull_d`
   timing for the refreshed-FICO rule, Lending Club's redistribution terms, FHFA HPI series IDs,
   and any OSFI citation. None is load-bearing for a number reported here.
4. **Should the "censor" dating fix (C4, rows 31-36) become the default for any future fit?**
   It closes 59-70% of the over-prediction everywhere measured, but a residual remains
   (worst in grade F/G) and the diagnosis was run after the 2020 mismatch was already known, so it
   cannot simply replace the frozen v1 result without a new pre-registration and a new 2020
   freeze. `results/v2.md` lays out the evidence either way.
