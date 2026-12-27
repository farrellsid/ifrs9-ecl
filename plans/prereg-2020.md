# 2020 pre-registration addendum (draft): what the frozen model predicts

Not committed. This is the worker's draft for Farrell's review; see the needs_decision this task returns for what to do with it.

Frozen model: fitted on data to Mar-2019 (M0 hazards, the §2.6 LGD mixture, the macro ladder's M3 rung). No refit.

## What is predicted

For every loan on the book at Mar-2019 that is also matched by `id` in the 2020 file (the go/no-go profiling step already found a share matched well above its 90% bar): **912,569** loans (of 912,609 on the book; 40 not matched and excluded from this freeze, not predicted for).

For each of Jan-Sep 2020, by state x grade (cells under 100 loans dropped, not merged):
- `predicted_cum_default_rate`: the frozen model's own cumulative probability of default from the snapshot through that month, from the unshifted M0 curve (no macro adjustment -- this is what the model itself expects, held fixed). Unlike `reserve_usd` below, this is deliberately NOT conditioned on the loan surviving to that month: it is the snapshot's own forecast, kept fixed, so it stays comparable across all nine months.
- `reserve_usd`: the IFRS 9 reserve the book would actually carry that month -- every loan aged to its true age at that month, EAD re-amortised, and the remaining-lifetime default/prepay hazard re-based so the frozen curve's month (age-at-snapshot - age-now) is "next month", not month 1 of the snapshot (P17: pricing every month off the snapshot's own first 12/lifetime months was a bug, not a simplification -- it made the reserve understate how the book runs off, and even on a dead-flat economy it would never fall as loans paid down or matured). On top of that aging, staging is re-evaluated with that month's actual state unemployment feeding the §2.5 PD-ratio SICR test (the only staging rule driven by a macro input); the 30-DPD backstop and the refreshed-FICO drop are 2019-03 facts and do not change month to month. Pricing (PD x LGD x EAD within a stage) uses the unshifted M0 curve throughout, exactly as the registered engine's base case does: M0 carries no macro term, so this freeze does not reprice a stage on macro, only re-stage it.
- `n_stage2`, `n_stage3`: the staging mix behind that month's reserve.

## The reserve, month by month (portfolio total, not the published table)

Mar-2019 baseline on this exact frozen population: **$1,196,806,220** (161,905 stage 2, 4,010 stage 3). This is not ecl.engine's own headline reserve (that is all 912,609 loans on the book; this freeze is 912,569, the 40 status-`Default` loans the 2020 file cannot match by id excluded) -- recomputed here on the identical population so the Jan-Sep series below is compared like for like.

| Month | Reserve ($, portfolio total) | of which SICR, net of aging | n stage 2 | n stage 3 | Max state UR seen |
|---|---|---|---|---|---|
| Jan-2020 | 1,048,930,883 | 0 | 161,905 | 4,010 | 5.6% |
| Feb-2020 | 1,015,878,077 | 0 | 161,905 | 4,010 | 5.7% |
| Mar-2020 | 981,608,423 | 0 | 161,905 | 4,010 | 7.2% |
| Apr-2020 | 946,949,575 | 233,199 | 167,071 | 4,010 | 30.5% |
| May-2020 | 911,417,417 | 0 | 161,905 | 4,010 | 24.7% |
| Jun-2020 | 876,252,348 | 0 | 161,905 | 4,010 | 18.9% |
| Jul-2020 | 841,362,404 | 0 | 161,905 | 4,010 | 16.7% |
| Aug-2020 | 806,690,615 | 0 | 161,905 | 4,010 | 13.9% |
| Sep-2020 | 772,633,142 | 0 | 161,905 | 4,010 | 13.3% |

"of which SICR, net of aging" is `sicr_extra_usd` (see decisions): the same month's aged pricing, staged at that month's real PD ratio/FICO rules minus staged at the 2019-03 baseline's rules -- isolating what staging alone is doing from the aging/runoff effect every month now carries (P17). A near-zero value most months means the SICR rules are not moving the reserve beyond what the book simply running off already would; it does not mean the reserve itself is flat.

The portfolio total above is every loan in the freeze, regardless of its (state, grade) cell's size. The published candidate table below drops cells under the 100-loan floor, which understates the true total by a modest, disclosed amount -- $8,402,047 at Sep-2020 (mostly thin grade-F/G x small-state cells) -- so the published sum and the portfolio total above must not be read as the same number.

**Apr-2020 is the one month the PD-ratio SICR rule fires above the 2019-03 baseline's staging**, net of aging/runoff: 5,166 more loans move to stage 2 than at the 2019-03 baseline (an extra +$233,199 on top of what that month's aging alone would reserve), then recedes in later months as the unemployment that drove it falls back. This is consistent with the single sharpest, shortest state-level shock in the window (a tourism/leisure-dependent state's unemployment rate briefly spiking far above anything else in the panel) rather than a broad, sustained deterioration -- the kind of distinction a snapshot-only reserve can miss and a month-by-month one shows directly.

## economy_aware: a second, macro-repriced series (Farrell's request, P16)

staging_only (above) now also reprices every month as the book ages (P17) -- but it never adds a macro term to the *hazard itself*: the curve it prices from is the unshifted M0 curve, re-based to the month's age, and nothing else. `economy_aware` is a second series in the same candidate parquet and row-level file (`series` column) that additionally reprices that same re-based curve's remaining-lifetime default hazard at each evaluation month with the frozen macro ladder's M3 rung, under a forward unemployment path that is **persistence**: the state unemployment rate known at month m is held flat for every future month. With the macro model's own 6-month lag, month m's level first enters the hazard 6 months after m -- intended, since a lifetime reserve prices the whole forward path, not just the next few months. Staging is identical to staging_only's for the same month (same `stage`, so the two series are comparable loan-for-loan and bucket-for-bucket); only the priced dollar amount within each bucket differs.

**This is not a validated macro model.** M3's 95% CR2 confidence interval for beta_ur covers zero (point +0.03493, CI [-0.00357, +0.07344]; g2_identified=0) -- the macro ladder's own verdict is "not identified". economy_aware is reported at all three (point, ci_lo, ci_hi) precisely because the point estimate alone would overstate how settled this is: it answers "what would a macro-aware version of this frozen model have demanded", not "what the data proves the macro effect to be".

| Month | Reserve @ beta_ur | Reserve @ ci_lo | Reserve @ ci_hi |
|---|---|---|---|
| Jan-2020 | 1,036,666,090 | 1,050,200,732 | 1,023,488,382 |
| Feb-2020 | 1,005,635,385 | 1,016,939,331 | 994,645,848 |
| Mar-2020 | 980,249,162 | 981,770,027 | 979,219,330 |
| Apr-2020 | 1,106,069,086 | 933,341,768 | 1,342,254,578 |
| May-2020 | 1,068,778,305 | 897,636,923 | 1,294,485,596 |
| Jun-2020 | 1,024,449,485 | 863,005,628 | 1,231,238,451 |
| Jul-2020 | 993,261,254 | 827,672,973 | 1,202,795,479 |
| Aug-2020 | 955,536,635 | 793,199,415 | 1,159,791,767 |
| Sep-2020 | 922,811,796 | 759,005,210 | 1,129,038,091 |

Apr-2020 @ beta_ur: **$1,106,069,086** (vs staging_only's $946,949,575 and the Mar-2019 baseline's $1,196,806,220). Sep-2020 @ beta_ur: **$922,811,796** (vs staging_only's $772,633,142). These two are the numbers logged to results/experiments.csv as `y2020_econ_reserve_apr` / `y2020_econ_reserve_sep`.

The training-range caveat below applies identically to economy_aware: persistence never introduces a state-month unemployment value economy_aware did not already see as an actual Jan-Sep 2020 reading (it only holds an already-observed value flat for later months), so no new out-of-range states are introduced beyond the ones flagged there.

Row-level detail (`data/processed/predictions_2020_full.parquet`) is kept only for the beta_ur point-estimate variant, not ci_lo/ci_hi: at 9 months x 912,569 loans, carrying all three betas at row level would roughly quadruple a file that is never committed, for sensitivity that is already fully reported in the published aggregate table above.

## Outcome definition (for T20, not computed here)

T20 will compare the above against loans that are, by the 2020 file's own snapshot month, 30+ days past due, charged off, or in an active hardship plan -- with a toggle to include or exclude the hardship-plan leg, since a loan in a hardship plan has not defaulted under this project's own §2.2 definition but is a materially different credit than a loan paying as scheduled. A loan not yet in any of those states "had not arrived by the snapshot": it may still default later, outside this data's observation window, and the wording must never read that as "never came".

## Fallback if the id-overlap flag had been 0

This freeze assumes the 2020 file's id overlap is high enough to match by id directly (it was, at the profiling step). Had it not been, the fallback is the public-aggregate version: the frozen model's demanded reserve for Apr-Sep 2020 vs the Fed's June 2020 scenario band, TD's disclosed reserve build, and the Fed's published consumer-loan charge-off and delinquency series -- no row-level 2020 file needed, labelled "outcomes are US bank consumer loans, not this portfolio". Not run here, since the id-matched path was available.

## Training-range caveat

**22 state(s) recorded actual unemployment above 14% in at least one of Jan-Sep 2020**: CA, FL, HI, IL, IN, KY, MA, MI, MS, NC, NH, NJ, NV, NY, OH, PA, RI, TN, VT, WA, WI, WV. Those state-months sit outside anything the macro ladder was fitted on; the model's number there is flagged, not suppressed.

## Honesty labels

- Frozen model, fitted on data to March 2019. The 2020 outcome was already public; this is a test, not a forecast made at the time.
- Outcomes observed to the snapshot month only; a loan whose outcome is unknown had not arrived by the snapshot, not "never came".
- Unemployment above about 14% is outside the model's training range.
- US unsecured personal loans. Bank figures are different loans: compare the shape, not the size.
- Aggregates only; no cell under 100 loans.
- Illustrative; not a bookable reserve.

## Row-level file

`data\processed\predictions_2020_full.parquet` (never committed; sha256 `ed0156ae217e15250ff48b63c4459a1af5ec07e530137a79b3bac8e95c7e8b8d`, also embedded in the candidate parquet's own metadata). One row per (loan, month, series): `id`, `cal_m`, `series` (`staging_only` or `economy_aware_beta_ur` -- the two CI-bound economy_aware variants are aggregate-only, see above), `predicted_cum_default_rate`, `pd_ratio`, `stage`, `reserve_usd`.

## Aggregate candidate

`results/predictions_2020_candidate.parquet`, 10,188 rows (month x series x state x grade, >=100-loan cells only). Columns: cal_m, series, state, grade, n_loans, predicted_cum_default_rate, reserve_usd, funded_amnt_usd, n_stage2, n_stage3, n_loans_dropped_subfloor. `series` is `staging_only`, `economy_aware_beta_ur`, `economy_aware_ci_lo` or `economy_aware_ci_hi`.

Written by `python -m ecl.predict2020 freeze`.
