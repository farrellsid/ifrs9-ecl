# ifrs9-ecl

Banks have to set money aside today for loans that may go bad later, and part of that amount
comes down to judgement calls. This project builds that reserve the way Canadian banks have to
under IFRS 9, on 2.26M public US consumer loans (Lending Club, 2007-2018). I then measured how
much the reserve moves when those judgement calls change, and checked a frozen copy of the model
against what actually happened in 2020.

Demo: https://farrellsid.github.io/ifrs9-ecl/ (source: `docs/index.html`). If you open the file directly (`file://`)
you get a blank page, because the data loads with `fetch()` and that only works when the page is
served over http(s).

Status: under construction. All numbers are US unsecured consumer credit. They are illustrative
and not bookable. Aggregates only: no raw loan rows are published, and no table cell covers
fewer than 100 loans.

<!-- results:start -->
**Reserve, 2019-03 snapshot** (912,609 loans, $14,591,904,925 lent): the 12-month ECL is $1,052,101,748 [run:r066] and the lifetime ECL is $1,755,699,835 [run:r067], so lifetime comes to 1.67x the 12-month figure [run:r068]. The staged reserve is $1,197,208,596, or $82.05 per $1,000 lent [run:r069][run:r070]. Staging ("significant increase in credit risk") accounts for 8.05% of that reserve [run:r071]. About 6.8pp of it comes from refreshed FICO and the other 1.29pp from the 30-days-past-due backstop [run:r073]. The macro PD-ratio rule contributes zero, and that follows from how the model is built rather than from the data: under realised 2019-03 unemployment it stages up zero loans at every threshold tested, 1.5x-4x [run:r072], because M0 has no macro term that could make a borrower look riskier. A 20-point refreshed-FICO drop on its own would move 13.79% of the reserve [run:r085] (40-point: 8.05% [run:r087]; 60-point: 4.95% [run:r089]).

**Macro ladder (A5):** the state-unemployment coefficient is not identified [run:r062], since its 95% CR2 interval covers zero. The as-of backtest (A13) points the same way. On 2016-19 the no-macro spine (M0) backtests best, with a mean absolute error of 0.155pp [run:r063], ahead of the state-UR model M2 (0.225pp [run:r064]) and the calendar-FE model M3 (0.345pp [run:r065]).

**Scenarios (A11/A12):** the probability-weighted reserve (40/30/20/10) is $1,209,724,067 [run:r092]. Stress (severe vs base) adds +6.41% at M3's point estimate, and anywhere from -0.63% to +13.99% at its CR2 bounds, a range reported because the macro link is not identified [run:r106].

**2020, frozen model vs what happened:** the model was fitted on data up to 2019-03, and its predictions were committed before the 2020 outcome was read. It predicted 16.30% cumulative default 18 months out, through Sep-2020 [run:r120]. The registered outcome definition is in `plans/prereg-2020.md`, committed before the 2020 outcome was read (see "Pre-registration" below). It counts a loan that is 30+ days late, charged off, in Default, or in an active hardship plan. On that definition the observed rate was 17.60% [run:r218], a +1.30pp gap [run:r219], so the frozen model slightly under-predicted on the definition that was actually registered. The strict definition leaves hardship plans out and gives 10.46% [run:r121], a -5.84pp gap, which is an over-prediction [run:r123]. That is a real number and I disclose it, but it departs from the registered definition, so it comes second. Both readings fit pandemic-era forbearance pushing losses past the end of this data's observation window (a loan that was not in distress yet had not got there by the snapshot, which is not the same as "never came"). The data here cannot rule out an ordinary model miss in the same direction, though. At Sep-2020 the frozen model asked for a reserve of $772,633,142 [run:r122], down from $1,196,806,220 at the 2019-03 snapshot on the same loans [run:r113]. The drop comes from the book aging (balances amortise and remaining lifetimes shrink) plus ordinary runoff. It is not a forward-looking economic adjustment, because the base series has no macro term. Disclosure twin: staging alone is 8.05% of this engine's reserve [run:r124], or 8.75% on TD's own basis, which measures the increment over the 12-month-only reserve instead of over the staged total [run:r124]. TD disclosed C$2,018M (a +31% lifetime-staging increment on its 12-month-only base, our calculation) and CIBC C$743M lower (2020 annual reports, Canadian dollars). These are different loans, so compare the shape and not the size.

Full detail, the honesty labels and the "press play on 2020" demo [run:r120] are in `docs/index.html` and `results/y2020.md`. Model-validation findings from a later review, which go beyond wording and are still open, are in `results/v2.md`.
<!-- results:end -->

## Pre-registration

The two pre-registration files are kept exactly as they were committed:

- `plans/preregistration.md`, written before any model was fitted.
  SHA-256 `feae149aa521ec25e3175b24acb6398d3451b7681e527402b751599465b1eeed`.
- `plans/prereg-2020.md`, committed together with the frozen predictions
  (`frozen/predictions_2020.parquet`, SHA-256
  `e6cc8153871b1531bd3602d3fd34bd82927aaa44495d86f51487de2b14993cc6`), before the 2020 outcome was
  read. SHA-256 `d3069f1bb6dea5f2df498415efe5ac431683ad2649c692e65803ae423dc2ceaf`.

The full development history, with timestamps, is kept privately and is available on request.

## How this was built

Built with AI coding assistance (Claude). I chose the questions, made the design calls and
checked the results.

## Data

Lending Club loan data as
redistributed on Kaggle / Hugging Face (no licence stated by the uploader; aggregates only), FRED
series (U.S. BLS, FHFA, Federal Reserve).
