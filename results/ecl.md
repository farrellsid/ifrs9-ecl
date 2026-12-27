# A10: the ECL engine, staging (§2.5) and the SICR sweeps

Snapshot Mar-2019; k = 6; LGD = 0.9162 (the §2.6 regime mixture, results/lgd_fit.json); discounting at each loan's own contractual rate.

**Illustrative, not a bookable reserve. US unsecured consumer loans (LendingClub, issued 2007-2018, snapshot March 2019). Aggregates only; no published cell under 100 loans.**

## The book

- 912,609 loans still on the balance sheet at Mar-2019, $14,591,904,925 originally lent.
- Status mix: {'Current': 878317, 'Late (31-120 days)': 21467, 'In Grace Period': 8436, 'Late (16-30 days)': 4349, 'Default': 40}.
- 6,890 are past their contractual maturity and still flagged open: they have no remaining contractual months, so they carry zero modelled PD and reserve nothing unless they are stage 3.
- 1,343 carry no usable refreshed FICO (last_fico_range_low missing or below 300); the A21 rule cannot fire for them and they are left in stage 1 by that rule rather than assumed to have deteriorated.
- 2,998 distinct (grade, term, vintage, FICO band, age) profiles carry the hazard curves.
- This is a narrower set than the 1,170,134 ids the 2020 data profile called "open at 2019-03": that count is every loan whose §2.2 exit type is `censored`, which also includes loans that reached maturity and paid off normally (a matured payoff is censored, not a prepayment event). Only the loans above are actually on the balance sheet at the snapshot and need a reserve.

## O2: 12-month versus lifetime

On the performing book (everything not credit-impaired at the headline staging), the 12-month expected credit loss is **$1,052,101,748** and the lifetime expected credit loss is **$1,755,699,835**: a ratio of **1.67x**. Stage-3 loans are excluded from both sides because their loss is LGD x EAD under either horizon and would dilute the ratio; their $48,743,676 is reported separately.

## The reserve, the way a bank discloses it

| Disclosure | Value |
|---|---|
| Reserve as staged (PD ratio >= 2.0x, refreshed-FICO drop >= 40 points, stage 3 at 4+ months) | $1,197,208,596 |
| Reserve if no performing loan were stage 2 (all 12-month) | $1,100,845,424 |
| Share of the reserve that exists only because of the SICR judgement | 8.05% |
| Reserve per $1,000 originally lent | $82.05 |
| Base-conditions / downside-conditions pair | base only (see below) |

This reserve is the base-conditions reserve: realised unemployment to 2019-03, with no forward macro path and no scenario weighting. The downside-only half of the CIBC-style disclosure triplet needs the scenario paths A11 builds (ecl.scenarios); `run(ur_shift=...)` is the hook it plugs into -- it shifts every projected month's default-hazard logit by beta_ur * ur_shift, so a +2pp downside is one call with ur_shift=2.0.

Stage mix at the headline configuration: 746,654 stage 1, 161,905 stage 2 (17,457 by the 30-DPD backstop, 0 by the PD-ratio rule, 144,448 by the refreshed-FICO rule; a loan can satisfy more than one), 4,050 stage 3.

| stage | n_loans | funded_amnt_usd | reserve_usd | share_of_reserve_pct | coverage_pct_of_funded |
|---|---|---|---|---|---|
| 1 | 746,654 | 12,090,510,000 | 870,169,822 | 72.68 | 7.20 |
| 2 | 161,905 | 2,435,120,625 | 278,295,098 | 23.25 | 11.43 |
| 3 | 4,050 | 66,274,300 | 48,743,676 | 4.07 | 73.55 |

## §2.5 stage-3 sensitivity

Moving the stage-3 proxy from 4 months since the last payment to 3 (the sensitivity the plan names) takes stage 3 from 4,050 to 9,223 loans and the reserve from $1,197,208,596 to $1,248,323,776.

## The PD-ratio SICR rule (§2.5), swept 1.5x to 4x

The §2.5 PD-ratio SICR test compares the loan's remaining-lifetime default probability at today's unemployment with the same horizon's probability at the unemployment that prevailed when it was issued. M0 carries no macro term, so the only thing that can move between those two readings is unemployment, entering the default hazard's logit through the macro ladder's state-UR coefficient: logit(h_now) = logit(h_M0) + beta_ur * (UR_state(2019-03) - UR_state(issue month)). The denominator is M0 untouched. Every other input -- grade, term, vintage, FICO band, age -- is identical on both sides by construction, which is exactly why an application-data-only spine produces a near-zero SICR signal: it cannot see a borrower deteriorate. That is the pre-registered null the plan's §5 bullet 2 names, and it is the reason A21 (refreshed FICO) exists.

G2's verdict (results/g2.json) is "not identified": M3's CR2 confidence interval covers zero and M5's beta is far outside +/-50% of M3's. The PD-ratio rule is still evaluated at M3's point estimate, because M3 is the rung §2.4 registers the verdict's interval on and a staging rule needs one number; the CI bounds are reported beside it as a range. Running the stress test at those bounds is A12's job (ecl.scenarios), not this engine's.

Observed PD ratios across the book: median 0.989, 99th percentile 1.010, maximum 1.024. Unemployment fell in almost every state between issue and 2019-03, so for most loans the ratio is **below** 1: on the pre-registered rule they have become *less* risky than at origination, which is what the macro data says.

**Summed over every threshold the plan sweeps, 1.5x to 4x, the PD-ratio rule stages up 0 loans.** That is a result, not a bug, and it is the null the pre-registration names: state unemployment moved by between -5.0pp and +0.7pp between issue and the snapshot (median -0.4pp), while the rise the lowest swept threshold would need is about 12pp. A reserve model built on application data plus one macro variable has no mechanism for a borrower to become riskier while the economy improves; the refreshed-FICO rule below does.

| pd_threshold | n_loans | ur_rise_needed_pp | n_loans_triggered |
|---|---|---|---|
| 1.5x | 912,609 | 11.6 | 0 |
| 2x | 912,609 | 19.8 | 0 |
| 2.5x | 912,609 | 26.2 | 0 |
| 3x | 912,609 | 31.4 | 0 |
| 3.5x | 912,609 | 35.9 | 0 |
| 4x | 912,609 | 39.7 | 0 |

The required rise is `log(threshold) / beta_ur`: exact for the odds ratio, and within a fraction of a percent of the lifetime-PD ratio at monthly hazards of a few tenths of a percent. About 20pp is roughly what the whole country did between February and April 2020 -- which is precisely why the frozen-model test on 2020 is the interesting one.

Sensitivity to G2's own uncertainty (the PD rule only, at each end of M3's CR2 interval):

| beta_ur_source | beta_ur | n_loans | max_pd_ratio | n_stage2_pd_rule | reserve_usd | sicr_share_of_reserve |
|---|---|---|---|---|---|---|
| ci_lo | -0.0036 | 912,609 | 1.0164 | 0 | 1,115,269,428 | 0.0129 |
| point | 0.0349 | 912,609 | 1.0238 | 0 | 1,115,269,428 | 0.0129 |
| ci_hi | 0.0734 | 912,609 | 1.0507 | 0 | 1,115,269,428 | 0.0129 |

## A21: the refreshed-FICO SICR rule, swept 20/40/60

Observed origination-minus-refreshed FICO drops: median 0 points, 90th percentile 60, 99th 150. The refreshed pull is dated about 2019-04 (one month after the snapshot) and is the only thing in the whole engine that can see a borrower deteriorate after origination; it is used as a staging observable at the snapshot, never as a feature of the fitted hazards.

## Both sweeps

| pd_threshold | fico_threshold | stage3_months | n_loans | n_stage1 | n_stage2 | n_stage3 | n_stage2_backstop | n_stage2_pd_rule | n_stage2_fico_rule | stage2_share_pct | reserve_usd | reserve_no_stage2_usd | sicr_share_of_reserve | ecl_per_1000_lent |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| off | off | 4 | 912,609 | 891,102 | 17,457 | 4,050 | 17,457 | 0 | 0 | 1.9129 | 1,115,269,428 | 1,100,845,424 | 0.0129 | 76.4307 |
| 1.5x | off | 4 | 912,609 | 891,102 | 17,457 | 4,050 | 17,457 | 0 | 0 | 1.9129 | 1,115,269,428 | 1,100,845,424 | 0.0129 | 76.4307 |
| 2x | off | 4 | 912,609 | 891,102 | 17,457 | 4,050 | 17,457 | 0 | 0 | 1.9129 | 1,115,269,428 | 1,100,845,424 | 0.0129 | 76.4307 |
| 2.5x | off | 4 | 912,609 | 891,102 | 17,457 | 4,050 | 17,457 | 0 | 0 | 1.9129 | 1,115,269,428 | 1,100,845,424 | 0.0129 | 76.4307 |
| 3x | off | 4 | 912,609 | 891,102 | 17,457 | 4,050 | 17,457 | 0 | 0 | 1.9129 | 1,115,269,428 | 1,100,845,424 | 0.0129 | 76.4307 |
| 3.5x | off | 4 | 912,609 | 891,102 | 17,457 | 4,050 | 17,457 | 0 | 0 | 1.9129 | 1,115,269,428 | 1,100,845,424 | 0.0129 | 76.4307 |
| 4x | off | 4 | 912,609 | 891,102 | 17,457 | 4,050 | 17,457 | 0 | 0 | 1.9129 | 1,115,269,428 | 1,100,845,424 | 0.0129 | 76.4307 |
| off | 20 | 4 | 912,609 | 638,245 | 270,314 | 4,050 | 17,457 | 0 | 252,857 | 29.6199 | 1,276,902,356 | 1,100,845,424 | 0.1379 | 87.5076 |
| off | 40 | 4 | 912,609 | 746,654 | 161,905 | 4,050 | 17,457 | 0 | 144,448 | 17.7409 | 1,197,208,596 | 1,100,845,424 | 0.0805 | 82.0461 |
| off | 60 | 4 | 912,609 | 806,132 | 102,427 | 4,050 | 17,457 | 0 | 84,970 | 11.2235 | 1,158,231,003 | 1,100,845,424 | 0.0495 | 79.3749 |
| 1.5x | 20 | 4 | 912,609 | 638,245 | 270,314 | 4,050 | 17,457 | 0 | 252,857 | 29.6199 | 1,276,902,356 | 1,100,845,424 | 0.1379 | 87.5076 |
| 1.5x | 40 | 4 | 912,609 | 746,654 | 161,905 | 4,050 | 17,457 | 0 | 144,448 | 17.7409 | 1,197,208,596 | 1,100,845,424 | 0.0805 | 82.0461 |
| 1.5x | 60 | 4 | 912,609 | 806,132 | 102,427 | 4,050 | 17,457 | 0 | 84,970 | 11.2235 | 1,158,231,003 | 1,100,845,424 | 0.0495 | 79.3749 |
| 2x | 20 | 4 | 912,609 | 638,245 | 270,314 | 4,050 | 17,457 | 0 | 252,857 | 29.6199 | 1,276,902,356 | 1,100,845,424 | 0.1379 | 87.5076 |
| 2x | 40 | 4 | 912,609 | 746,654 | 161,905 | 4,050 | 17,457 | 0 | 144,448 | 17.7409 | 1,197,208,596 | 1,100,845,424 | 0.0805 | 82.0461 |
| 2x | 60 | 4 | 912,609 | 806,132 | 102,427 | 4,050 | 17,457 | 0 | 84,970 | 11.2235 | 1,158,231,003 | 1,100,845,424 | 0.0495 | 79.3749 |
| 2.5x | 20 | 4 | 912,609 | 638,245 | 270,314 | 4,050 | 17,457 | 0 | 252,857 | 29.6199 | 1,276,902,356 | 1,100,845,424 | 0.1379 | 87.5076 |
| 2.5x | 40 | 4 | 912,609 | 746,654 | 161,905 | 4,050 | 17,457 | 0 | 144,448 | 17.7409 | 1,197,208,596 | 1,100,845,424 | 0.0805 | 82.0461 |
| 2.5x | 60 | 4 | 912,609 | 806,132 | 102,427 | 4,050 | 17,457 | 0 | 84,970 | 11.2235 | 1,158,231,003 | 1,100,845,424 | 0.0495 | 79.3749 |
| 3x | 20 | 4 | 912,609 | 638,245 | 270,314 | 4,050 | 17,457 | 0 | 252,857 | 29.6199 | 1,276,902,356 | 1,100,845,424 | 0.1379 | 87.5076 |
| 3x | 40 | 4 | 912,609 | 746,654 | 161,905 | 4,050 | 17,457 | 0 | 144,448 | 17.7409 | 1,197,208,596 | 1,100,845,424 | 0.0805 | 82.0461 |
| 3x | 60 | 4 | 912,609 | 806,132 | 102,427 | 4,050 | 17,457 | 0 | 84,970 | 11.2235 | 1,158,231,003 | 1,100,845,424 | 0.0495 | 79.3749 |
| 3.5x | 20 | 4 | 912,609 | 638,245 | 270,314 | 4,050 | 17,457 | 0 | 252,857 | 29.6199 | 1,276,902,356 | 1,100,845,424 | 0.1379 | 87.5076 |
| 3.5x | 40 | 4 | 912,609 | 746,654 | 161,905 | 4,050 | 17,457 | 0 | 144,448 | 17.7409 | 1,197,208,596 | 1,100,845,424 | 0.0805 | 82.0461 |
| 3.5x | 60 | 4 | 912,609 | 806,132 | 102,427 | 4,050 | 17,457 | 0 | 84,970 | 11.2235 | 1,158,231,003 | 1,100,845,424 | 0.0495 | 79.3749 |
| 4x | 20 | 4 | 912,609 | 638,245 | 270,314 | 4,050 | 17,457 | 0 | 252,857 | 29.6199 | 1,276,902,356 | 1,100,845,424 | 0.1379 | 87.5076 |
| 4x | 40 | 4 | 912,609 | 746,654 | 161,905 | 4,050 | 17,457 | 0 | 144,448 | 17.7409 | 1,197,208,596 | 1,100,845,424 | 0.0805 | 82.0461 |
| 4x | 60 | 4 | 912,609 | 806,132 | 102,427 | 4,050 | 17,457 | 0 | 84,970 | 11.2235 | 1,158,231,003 | 1,100,845,424 | 0.0495 | 79.3749 |
| 2x | 40 | 3 | 912,609 | 746,654 | 156,732 | 9,223 | 12,284 | 0 | 144,448 | 17.1741 | 1,248,323,776 | 1,156,404,164 | 0.0736 | 85.5491 |

## By grade, at the headline staging

| grade | n_loans | funded_amnt_usd | ecl_12m_usd | ecl_lifetime_usd | reserve_usd | n_stage2 | n_stage3 | ecl_lifetime_over_12m | ecl_per_1000_lent | stage2_share_pct |
|---|---|---|---|---|---|---|---|---|---|---|
| A | 197,839 | 3,057,105,525 | 79,521,334 | 137,914,033 | 87,249,187 | 24,980 | 279 | 1.73 | 28.54 | 12.63 |
| B | 270,462 | 4,202,846,950 | 211,892,128 | 374,129,555 | 240,250,317 | 43,413 | 922 | 1.77 | 57.16 | 16.05 |
| C | 267,738 | 4,354,352,175 | 363,409,848 | 619,907,066 | 411,764,136 | 51,540 | 1,394 | 1.71 | 94.56 | 19.25 |
| D | 122,780 | 2,022,465,125 | 250,218,441 | 410,555,083 | 284,087,556 | 27,155 | 892 | 1.64 | 140.47 | 22.12 |
| E | 41,453 | 712,857,775 | 103,984,365 | 155,354,307 | 117,850,518 | 10,962 | 392 | 1.49 | 165.32 | 26.44 |
| F | 9,495 | 184,566,325 | 35,450,942 | 49,152,638 | 40,054,289 | 2,899 | 123 | 1.39 | 217.02 | 30.53 |
| G | 2,842 | 57,711,050 | 14,091,524 | 18,483,132 | 15,952,592 | 956 | <100 | 1.31 | 276.42 | 33.64 |

## What this does not show

- The k-month dating lag means no default can be dated before loan age 6, so a loan younger than that at the snapshot carries no modelled default risk for its first few months. That understates the 12-month ECL of the youngest cohort. It is a property of the pre-registered §2.2 dating rule, not a fitted result.
- G1 (results/g1-review.md) failed its grade-level bar for grade A, 2014 and 2015, 36-month: the recorded overlay is +0.6 to +0.7pp on those cells' 36-month cumulative default. No overlay is applied to the reserve here -- §2.1 asks for it to be quantified and disclosed, and that is where it lives.
- No scenario weighting, no forward macro path, and no post-model management overlay.
- Days-past-due is not in this data: the stage-3 proxy counts months since the last payment instead, which is why §2.5 calls it a proxy.

Written by `python -m ecl.engine run` on 2026-06-16.
