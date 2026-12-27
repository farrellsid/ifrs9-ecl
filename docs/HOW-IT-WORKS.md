# How this works

This is a technical walkthrough of the IFRS 9 ECL engine, written for someone who wants to check
or extend the code. If you only want the headline numbers, read `results/memo.md` (the narrative)
and `results/summary.md` (the one-pager). Every module below lives under `ecl/`. Each core
interface is specified by a test under `tests/acceptance/`, and each CLI runs as
`python -m ecl.<module> <command>`.

## 1. Data and the panel

`ecl/data.py` loads `data/raw/accepted_varchar.parquet` (2,260,701 Lending Club loans,
2007-2018) through DuckDB with `memory_limit='3GB'` and `threads=4`, and selects only the columns
a given step needs. Every column is kept as varchar so that pyarrow never has to guess a type on
a 151-column file. The loader applies `DENYLIST`, a broad set of post-origination and outcome
columns (status, payment history, recoveries, settlement, hardship, `last_*`). A unit test checks
that list against the real schema, which covers more than the handful of columns the
acceptance test looks at. The point is that no later feature choice can leak an outcome into a
predictor.

`ecl/exits.py` implements the plan's §2.2 default-dating rule:

- Default month = min(last payment, settlement-flag date) + k, for settled charge-offs.
- Default month = last payment + k, for unsettled charge-offs with a payment.
- Default month = issue month + k (the fallback of last resort), for charge-offs with no
  payment at all.
- Every default month is capped at 2019-03 (the snapshot).
- Prepay = Fully Paid with the last payment ≥ 3 months before maturity.
- Censored: matured loans and loans open at the snapshot.
- Excluded: Iowa and "does not meet the credit policy" loans (a sensitivity run includes them).

`k` matters more than any other constant in the project. `ecl/kevidence.py` derives it from the
data once, before any model exists. Among non-settled charge-offs it computes
`gap = snapshot_month − last_payment_month`, finds the smallest gap at which more than 20% of
loans show recoveries > 0, and subtracts 1. On the real panel that gap is 7 (22.1% recoveries,
`results/k_evidence.md`), so k=6. The value is fixed in `results/k.json` and never revisited,
apart from the one sensitivity value named in advance, k=5.

`ecl/panel.py` builds the loan-month cells entirely inside DuckDB. The loan-month expansion
(`UNNEST(generate_series(1, exit_age))`) is never materialised row by row in pandas: 2.26M loans
times their months at risk is tens of millions of rows, more than the project's pandas rule
allows next to a GPU job on the same 16GB machine. A cell is a unique combination of (grade,
term, vintage, FICO band, age, calendar month [, state, for the macro panel]) and carries an
at-risk count plus default and prepay counts. `--k auto` reads `results/k.json`.

## 2. The hazard model

`ecl/hazard.py` fits cause-specific binary logits on cell counts. For discrete-time competing
risks this is exact, and it is the only approach that scales to this data without expanding
loan-months in pandas. Fixed effects go into a hand-built sparse (scipy CSC)
dummy matrix with stored reference categories. The code does not use glum's native categorical-formula
path, because glum returns `NaN` for a category it has not seen at predict time. A hazard model
here has to predict on vintages, states or FICO bands that a given fit never saw, so the custom
encoder falls back to the reference level for anything unseen.

`ecl/fit.py` (`python -m ecl.fit m0`) fits M0, the no-macro PD/prepay spine, on
(age, grade, term, vintage, FICO band) cells summed over calendar month. Summing this way is
exact: a unit test fits both the raw and the summed design and checks that the coefficients
match. Two structural-zero rules come out of §2.2, and the fit does not converge without them:

1. The default design is restricted to age ≥ k. §2.2 cannot date a default before loan age k,
   so ages 1..k-1 are perfectly separated (0 defaults at ages 1-2 under k=6). Leaving them in
   makes the IRLS Hessian exactly singular. That is how the rule was found: a 5% sample fit died
   this way before the filter existed, rather than anyone spotting it in the plan first.
   `predict_hazards` returns exactly 0 below age k.
2. The prepay design is restricted to age ≤ term − 3. Under §2.2 a loan cannot prepay in its
   last 3 contract months, so those loan-months carry 0 prepay events. Keeping them distorts the
   monthly age effect that all terms share. 64.5% of age-34 at-risk months belong to 36-month
   loans that can no longer prepay, and they drag the pooled age-34 prepay hazard down to 0.0070,
   while 60-month loans at the same age actually run at 0.0198. G1 reads the 36-month curve at
   exactly that point. `predict_hazards` returns exactly 0 outside that window.

Ages beyond 60 (the longest contractual term) are pooled into one `61+` level. These months are
a dating artefact (0.011% of loan-months), not real risk, and no `lifetime_curves` call reads
them because curves stop at the contractual term. The fit is unpenalised (`l2=0.0` by default).
With only 78-79 coefficients against ~250k defaults and ~46M loan-months, a penalty has nothing
to stabilise. Leaving it off also means the logged log-likelihoods are true maxima, and G1's
vintage effects are not shrunk toward each other before the test that checks them.

Always call `model.predict_hazards(frame)` or `ecl.fit.lifetime_curves(...)`. Do not call
`model.default.predict` or `model.prepay.predict` directly. Each cause's design is missing the
age levels outside its own risk set, and the raw `predict` would quietly fall back to the
reference age's hazard there, which gives a wrong number that looks plausible.
`lifetime_curves` is the safe bulk wrapper. It returns `month_ahead/age/hazard_*/marginal_*/cif_*/surv`
and takes an `age_from=a` option for the remaining-lifetime curve conditional on survival to
age `a`, which the PD-ratio SICR rule needs.

## 3. The benchmark and the G1 check

`ecl/km.py` computes the Aalen-Johansen cumulative incidence of default instead of
1-Kaplan-Meier. 1-KM treats a prepaid loan as if it could still have defaulted, so it overstates
default wherever prepayment is common. One grade (C, portfolio level) is
also reported as 1-KM to show the size of that bias: the gap is 7.75pp at 36 months
(`aj_vs_1minuskm_gap_pp_36m`, [run:r015]), so the competing-risk correction changes the answer
by a real amount.

`ecl/g1.py` implements the §2.1 seasoned-vintage test. It re-estimates only the vintage fixed
effect for the 2014/2015, 36-month cohort from ages [k, 12], holds the rest of M0's fit, and
predicts cumulative default at 24 and 36 months. Under k=6, ages [k, 12] means ages 6-12, so
seven informative months and not twelve. Ages 1-5 carry almost no default risk under the dating
rule (the snapshot cap pulls 122 defaults back into them, and the age ≥ k design excludes those
either way), which is easy to forget if you read "ages 1-12" literally. The module also reports
the unseasoned forecast (2013's vintage effect carried forward unchanged) as a drift exhibit,
and `aj_naive_benchmark_cif` for D9's trigger (a).

## 4. The macro ladder

`ecl/macro.py` builds a second panel with state in place of FICO band, loads state-level
unemployment from `data/raw/fred/`, and fits the same cause-specific logit, adding a
calendar-month macro term step by step across six rungs (M1→M5, HPI, placebo). It uses CR2
(Bell-McCaffrey) sandwich standard errors clustered by state, applied to the GLM's final IRLS
weighted-least-squares step, with t(50) critical values. That is the standard small-sample
correction at ~50 clusters, where CR1 over-rejects. A cluster bootstrap was costed and rejected:
the fit alone would take ~1.3 compute-hours before counting the redraw and re-encoding cost.

Unemployment is read at `loan-month − k`. §2.2 dates a default at (last payment | settlement |
issue) + k, so a cell that books an event at calendar month t describes a borrower who actually
stopped paying at t−k. The economy that could plausibly have caused it is the one at t−k, not t.
The lag is the project's own dating constant and was never tuned.

The first three calendar quarters of the panel (2007Q4-2008Q2) have zero dated defaults. That is
censoring at the start of the panel (§2.2 cannot date anything before age k, and 2007 volume was
tiny), not a quiet period. Those quarters are dropped from every rung, including M1/M2, which have
no quarter term and could technically keep them, so all six rungs are fit on one sample. Keeping
them makes a quarter-FE rung's Hessian exactly singular, for the same reason as M0's age-floor
rule above.

The verdict rule (§2.4): "estimated" needs M3's CI to exclude 0, the betas of M5 and the HPI rung
to sit within ±50% of M3's, and the 12-month-lead placebo to be insignificant at 5%. Otherwise
the verdict is "not identified." On the real panel three of the four sub-tests fail
(`g2_identified` [run:r062]), so, as the same section says, the downstream stress test runs at
M3's CI bounds rather than its point estimate.

## 5. The as-of backtest

`ecl/asof.py` (A13, §2.7) refits M0/M2/M3 on cells with `cal_m ≤ 2015-12` and predicts forward to
2019-03 under realised unemployment the whole way. This backtests the model shapes. It is not a
scenario forecast; hypothetical paths are used in A11/A12. M3's calendar-quarter effect has no
value to predict with past the training window, so it is frozen at the mean of its own fitted
effect over the last 4 trained quarters. Vintages and categories that never appear before the
censor fall back to the reference level, the same convention `ecl.hazard` uses for unseen
categories everywhere else. `fico_band` needs no refit inside the window because it is a fixed
binning of origination FICO. The plan originally said "refit the score
band", which assumed a fitted score.

## 6. LGD, EAD, and curtailment

`ecl/ead.py`: `EAD(t) = scheduled_balance(t−k) + k months of accrued interest`, where
`scheduled_balance` is a closed-form amortization formula. It is vectorised instead of looping
per step. It matches a loop-based test fixture to <1e-6 and runs on ~900k+ survivors in
milliseconds instead of minutes. The curtailment check compares `out_prncp` (actual remaining
principal) with the scheduled balance for survivors. Observed/expected curtailment is 0.9943
portfolio-wide (`results/curtailment_by_grade.csv`), which means borrowers pay down almost
exactly on the scheduled amortization path, neither much faster nor much slower.

`ecl/lgd.py` is a two-component mixture.
- `LGD_none` = exposure-weighted mean realized LGD on non-settled 2007-13 charge-offs: 0.9245
  (n=32,951).
- `LGD_settle` = the same, on loans with `settlement_status == COMPLETE`, any vintage: 0.6914
  (n=14,262).
- `p_settle`, the mixture weight, is the COMPLETE-settlement share of 2016-18 charge-offs:
  0.0352 (n=116,295). It uses the recent regime and not 2007-13 because settlement activity
  grew over the platform's life. It is labelled a lower bound because the settlement flag is
  still accruing for recent vintages.
- `LGD_mixture = p_settle × LGD_settle + (1 − p_settle) × LGD_none` = 0.9162.
- Recoveries are discounted at each loan's own contractual interest rate over a 12-month lag
  (the standard "discount at the original EIR" convention), with a sensitivity check at 6 and
  18 months.

## 7. The engine: staging and ECL

`ecl/engine.py` (A10) computes `stage` (1/2/3) and `ecl_loan` (PD × LGD × EAD, net of
prepayment, over the relevant horizon) for each loan, then aggregates across the book.

- Stage 3 is Default status, or "Late (31-120 days)" with ≥4 months since the last payment
  (sensitivity: 3 months). Stage 2 is the rest of "Late (31-120 days)", which is the 30-DPD
  backstop. Grace and "Late (16-30 days)" do not trigger the backstop. Those loans go through
  the SICR rules below like any current loan.
- PD-ratio SICR: `logit(h_now) = logit(h_M0) + beta_ur × (UR_state(2019-03) − UR_state(issue))`.
  M0 has no macro term, so on this side of the test unemployment is the only thing that can
  differ between "now" and "at origination". The threshold is swept from 1.5x to 4x and
  evaluated at M3's point beta_ur, with the CI bounds reported alongside because G2 says "not
  identified". A staging rule needs one number to act on even when the ladder behind it is
  uncertain.
- Refreshed-FICO SICR: a drop of ≥X points in `last_fico_range_low` vs. origination FICO, swept
  at 20/40/60. Apart from macro aggregates, this is the only rule in the engine that uses
  information observed after origination, and that is why it carries the real signal and the
  PD-ratio rule does not (see §3 of `results/memo.md`).
- 1,343 loans have no usable refreshed FICO. That rule leaves them in stage 1 rather than
  assuming they deteriorated. 6,890 loans are past contractual maturity (horizon 0, so they
  reserve nothing unless they are stage 3); they are disclosed, not dropped.

## 8. Scenarios and stress

`ecl/scenarios.py` (A11/A12) calls `ecl.engine`'s private helpers directly
(`_shift_default_hazard`, `_resolve_k`, `_load_lgd`, `_load_beta_ur`, `_state_ur_wide`,
`_profiles`, `_md`) instead of reimplementing the pricing path. If the internals of `engine.py`
change shape, `scenarios.py` has to change with them, and that is intended. There is no
public API for this because A11/A12 was always going to be a sibling of `engine.py`, not a
reusable scenario layer.

`run(ur_shift=PP)` adds `beta_ur × ur_shift` to the default-hazard logit of every projected month
before the curves are built. It leaves prepayment alone (the macro ladder has no prepay term),
and it does not restage the book against a scenario-specific PD ratio: staging stays as of the
2019-03 snapshot throughout, as §2.5 registered it. `ecl.engine.weighted(...)` checks that the
scenario and weight mappings cover the same keys and that the weights are non-negative and sum
to 1. If not, it raises instead of quietly renormalising.

The non-linearity gap is the probability-weighted ECL across four separately priced scenarios,
minus the ECL priced once at the probability-weighted blended path. It is small but positive
($347,500, [run:r100]). That suggests the engine's loss response is close to linear over the
range these four scenario paths cover; nothing in the setup forces it to be large or small.

## 9. The v2 diagnostic refit: not blind, not a replacement

After the project was finished, four AI review agents (an IFRS 9 model-validation read, a claim
audit, and two plain-language reads) read it and flagged a likely dating bug (finding C4). `ecl.exits.exit_table`
books a charge-off whose §2.2-dated default month falls after the snapshot as a default dated at
the snapshot, which piles every such loan into one calendar month when it should be left
censored. To test this, `ecl.exits.exit_table` gained a `default_after_snapshot` parameter.
`"cap"` is v1's original behaviour, unchanged and still the default. `"censor"` is the fix under
test: the loan is censored at the snapshot instead of booked there as a dated default.

`ecl/v2.py` (`python -m ecl.v2 run [--limit N] [--k auto|<int>] [--l2 X]`) is the full
diagnostic pipeline for C4. It rebuilds the loan-month cells under `"censor"` and refits M0 on
them with the same spec, k and terms as the registered fit, so only the exit rule differs. Then
it re-runs G1, A13 and the engine against that refit by calling the real v1 functions
(`ecl.g1.run_g1`, `ecl.asof.run_asof`, `ecl.engine.run`), with v2's own output paths. Each of
those functions got optional path/arm/min_cell parameters for this, and their defaults keep the
original v1 behaviour, so a plain v1 call is unchanged. The module also builds a fresh, aligned
(k-dated) 2020 comparison and the four post-freeze checks named in the reviewers' findings. It
never reads or writes anything under `data/processed/` or `results/` directly. Everything v2
touches lives under `data/processed/v2/` and `results/v2/`, so running it cannot overwrite any
of v1's committed, frozen artefacts.

This refit is not blind. It was designed and run after the reviewers had seen the 2020 mismatch
and proposed C4 as the cause, which is the reverse of how v1's frozen 2020 test was built
(predictions committed before the outcome was read). `results/v2.md` says so on its first page so
that nobody downstream mistakes v2 for a second frozen prediction. It is a diagnosis placed next
to the committed v1 numbers, and it changes none of them. On the real, full 912,609-loan book at
k=6 (`results/v2.md`, `results/v2/*.{md,json}`; run ids r172-r217), the fix closes 59-70% of the
2020/pre-COVID over-prediction at every checkpoint tested. A residual that rises with grade
survives (worst in F/G). A separate -0.114pp uniform A13 under-prediction is also untouched; it
shows up in every quarter except 2019Q1 and is identical between v1 and v2 to four decimals. See
`results/memo.md` §4a for the full numbers and `results/v2.md` for every table.

## 10. The 2020 freeze

The freeze uses three separate modules so that no code that predicts can ever see a 2020 outcome.
The code-scan test (`tests/acceptance/test_gate.py`) checks this separation, so it is
enforced and not just a convention:

- `ecl/lc2020_profile.py`: the code scan exempts a file from `require_frozen_2020` only if
  its name contains "profile". It reports structural facts only (column diff, snapshot month,
  id-overlap rate) and writes an id-only match file
  (`data/processed/open_2019_matched_ids.parquet`). It never reads a status, date or outcome
  column from the 2020 file.
- `ecl/predict2020.py`: reads only the id-match file and the M0/LGD/macro artefacts that
  were already fitted before 2020. It calls `ecl.gate.require_frozen_2020` and writes
  `frozen/predictions_2020.parquet`, which was committed before the 2020 test ran.
  It produces two series. `staging_only` re-ages the book each month and re-stages it with that
  month's real unemployment feeding the PD-ratio rule, but prices off the unshifted M0 curve, so
  the hazard itself has no macro term. `economy_aware` also reprices the hazard at M3's beta_ur,
  reported at the point estimate and both CI bounds because the ladder's verdict is "not
  identified".
- `ecl/y2020.py`: the only module that opens
  `data/raw/lc2020/Loan_status_2007-2020Q3.gzip`, gated on `ecl.gate.require_frozen_2020`. It
  joins the frozen predictions to the 2020 file's own loan-status columns by id inside DuckDB
  (the 2.9M-row file is never loaded into pandas) and writes the comparison.

The populations are easy to mix up, so here they are exactly. The 2020 profile's 1,170,134-id "open at
2019-03" file is every loan whose §2.2 exit type is `censored`. That includes loans that had
already matured and paid off by the snapshot, since under §2.2 a payoff within 3 months of
maturity is `censored` and not a prepay event. The engine's actual on-book population is 912,609
loans. The 2020 freeze's population is 912,569: the 912,609 minus 40 loans with a literal
`Default` status that are not in the profile's censored-id match list. That is the more likely reading,
given that the id file is built from `exit_table`'s `censored` loans specifically, but it has not
been confirmed by a row-level read, so verify it in code before relying on it.
`ecl.engine.open_book(loans, k)` is the one place this population is defined, and nothing
downstream should re-derive it.

## 11. Publishing rules and pre-registration checks

`ecl/publish.py`: `check_table` enforces the standing rule wherever a result leaves this process.
No row-level id column is allowed (`id`, `loan_id`, `member_id` are denylisted by name), and no
aggregate cell can cover fewer than 100 loans. Every `results/*.csv` written by a CLI passes
through this function before it reaches disk.

A separate, looser rule covers the sub-counts inside a cell that has already cleared the
floor. A (state, grade) row with 417 loans can still have 1 of them in stage 3. In `ecl.engine`,
`_mask_small_counts` already masks the stage sub-counts in `ecl_by_grade.csv` at the 100-loan
floor, which is stricter than this rule requires, so it complies. `ecl.report.mask_small_counts` masks
the `n_stage2`/`n_stage3`/`n_distress` columns of `results/y2020_state_grade.csv` at the 10-loan
floor that this rule actually sets, as a `build()` post-process on the file `ecl.y2020` has already
written. `tests/test_publish_small_counts.py` scans every `results/*.csv` for a raw sub-count of
1-9. It is the only guard for this rule that covers every CSV, including any writer that forgets
to call a masking helper; today only two writers call one.

`ecl/gate.py` has two functions, `require_preregistered` and `require_frozen_2020`. Each checks
that a specific file exists, is tracked by git, and is clean. Being present is not enough: an
untracked or dirty copy does not pass the check. An acceptance test scans the source code of every
module that could plausibly fit a model or read the 2020 file and confirms the check call is
actually in the call path. That way the check cannot be satisfied by committing the file and
then quietly removing the call.

`ecl/experiments.py`: `log_run` appends one row per number to `results/experiments.csv`
(`run_id, date, commit, arm, metric, value, baseline_run_id, outcome, notes`). Every number
quoted anywhere in the project traces back to exactly one row here by its run id. This file is
the audit trail; the prose in the `.md` files is not.

## 12. Reproducing a result

Every module above can be run directly:

```
E:/venvs/ifrs9-ecl/Scripts/python.exe -m ecl.panel build --k auto
E:/venvs/ifrs9-ecl/Scripts/python.exe -m ecl.fit m0
E:/venvs/ifrs9-ecl/Scripts/python.exe -m ecl.g1 run --k auto
E:/venvs/ifrs9-ecl/Scripts/python.exe -m ecl.macro ladder
E:/venvs/ifrs9-ecl/Scripts/python.exe -m ecl.asof run
E:/venvs/ifrs9-ecl/Scripts/python.exe -m ecl.engine run
E:/venvs/ifrs9-ecl/Scripts/python.exe -m ecl.scenarios run
E:/venvs/ifrs9-ecl/Scripts/python.exe -m ecl.y2020 run
E:/venvs/ifrs9-ecl/Scripts/python.exe -m ecl.report build
E:/venvs/ifrs9-ecl/Scripts/python.exe -m ecl.v2 run
```

The first eight run the pre-registration checks where the plan requires it, and each logs its own numbers and writes
its own `results/*.md`/`*.json`. `ecl.v2 run` (last, §9) is the only command here that touches
no v1 artefact. It is the diagnostic refit, not a reproduction of the registered result, and it
writes only under `data/processed/v2/`/`results/v2/`. The acceptance tests
(`tests/acceptance/test_<name>.py`, for `data`, `exits`, `panel`, `km`, `hazard`, `macro`, `ead_lgd`,
`engine`, `publish`, `gate`) are the real specification for every module's interface. `pytest -q`
runs the full suite (286 tests, 0 skipped at the time of writing).
