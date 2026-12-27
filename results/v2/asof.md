# A13: the calendar as-of backtest (plan §2.7 V2/A13, menu A13)

Generated 2026-06-28 by `python -m ecl.asof run` at k=6, l2=0.0. Fit on loan-months with cal_m <= Dec-2015; predict Jan-2016 through Mar-2019. Default hazard only. Numbers are **illustrative, not bookable**; US unsecured consumer loans.

fico_band is a fixed binning of origination FICO: it needs nothing fitted and is unchanged inside the 2016-2019 window, so unlike the plan's original wording ("refit the score band"), A13 has no score refit to do. M0's fico_band term is exactly the registered binning; only its *hazard coefficients* come from the censored (<= 2015-12) panel, the same as every other M0 term.

state unemployment is read at its actual historical value throughout -- for fitting (cal_m <= Dec-2015) and for prediction (Jan-2016..Mar-2019) alike, at the same k-month lag as the registered G2 ladder. This is a backtest of the model shapes M0/M2/M3 already describe, not a forecast under an assumed macro path -- that is A11/A12's job, run on scenario UR paths instead.

loans issued after the censor date (vintage 2016+) appear only in the observed counts, never in training, so the model has not fitted a dummy for that vintage (or, for M2/M3, any other category -- e.g. a state -- entirely absent before 2015-12). Their predicted hazard falls back to the reference level for that term, the same already-established convention ecl.hazard uses for any unseen category. This is a disclosed approximation, not an error.

## Summary

| model | spec | at-risk-weighted mean abs err (pp) | fit cells | fit coefs | quarters predicted |
|---|---|---|---|---|---|
| M0 | age/grade/term/vintage/fico_band, no macro | 0.116 | 119,298 | n/a | 13 |
| M2 | age/grade/term/vintage + state UR + state FE | 0.175 | 656,541 | 120 | 13 |
| M3 | M2 + calendar-quarter FE, frozen at the last 4 trained quarters' mean | 0.295 | 656,541 | 149 | 13 |

No pre-registered pass/fail bar applies to A13 (unlike G1's §2.1 bars): it is not one of the two D9 triggers in plan §2.3, so this is read as a descriptive comparison -- does adding realised macro information (M2, M3) change the backtest error relative to the pure PD spine (M0) -- not a gate.

M3's calendar-quarter fixed effect is frozen at +0.9570 (logit scale), the mean of its own fitted effect over its last 4 trained quarters (2015Q1, 2015Q2, 2015Q3, 2015Q4), and that one frozen value is used for every predicted quarter in Jan-2016..Mar-2019.

## M0: observed vs. predicted default rate by calendar quarter

| quarter | at-risk loan-months | observed defaults | observed rate (%) | predicted defaults | predicted rate (%) | abs err (pp) |
|---|---|---|---|---|---|---|
| 2016Q1 | 1,984,478 | 9,318 | 0.470 | 7650.3 | 0.386 | 0.084 |
| 2016Q2 | 2,226,394 | 9,818 | 0.441 | 8763.3 | 0.394 | 0.047 |
| 2016Q3 | 2,361,912 | 11,370 | 0.481 | 10109.8 | 0.428 | 0.053 |
| 2016Q4 | 2,469,077 | 14,474 | 0.586 | 11597.1 | 0.470 | 0.117 |
| 2017Q1 | 2,559,776 | 18,027 | 0.704 | 12870.7 | 0.503 | 0.201 |
| 2017Q2 | 2,603,521 | 17,409 | 0.669 | 13732.5 | 0.527 | 0.141 |
| 2017Q3 | 2,687,587 | 18,029 | 0.671 | 14535.4 | 0.541 | 0.130 |
| 2017Q4 | 2,787,080 | 18,802 | 0.675 | 15099.1 | 0.542 | 0.133 |
| 2018Q1 | 2,854,295 | 20,386 | 0.714 | 15622.2 | 0.547 | 0.167 |
| 2018Q2 | 2,891,635 | 19,275 | 0.667 | 16011.7 | 0.554 | 0.113 |
| 2018Q3 | 2,970,739 | 18,890 | 0.636 | 16456.0 | 0.554 | 0.082 |
| 2018Q4 | 3,044,101 | 19,243 | 0.632 | 16793.5 | 0.552 | 0.080 |
| 2019Q1 | 2,974,100 | 20,984 | 0.706 | 17033.5 | 0.573 | 0.133 |

## M2: observed vs. predicted default rate by calendar quarter

| quarter | at-risk loan-months | observed defaults | observed rate (%) | predicted defaults | predicted rate (%) | abs err (pp) |
|---|---|---|---|---|---|---|
| 2016Q1 | 1,407,297 | 9,318 | 0.662 | 7623.0 | 0.542 | 0.120 |
| 2016Q2 | 1,610,837 | 9,818 | 0.609 | 8741.9 | 0.543 | 0.067 |
| 2016Q3 | 1,814,049 | 11,370 | 0.627 | 10085.3 | 0.556 | 0.071 |
| 2016Q4 | 1,991,399 | 14,474 | 0.727 | 11495.2 | 0.577 | 0.150 |
| 2017Q1 | 2,079,649 | 18,027 | 0.867 | 12661.9 | 0.609 | 0.258 |
| 2017Q2 | 2,125,049 | 17,409 | 0.819 | 13380.4 | 0.630 | 0.190 |
| 2017Q3 | 2,162,931 | 18,029 | 0.834 | 13969.0 | 0.646 | 0.188 |
| 2017Q4 | 2,203,681 | 18,802 | 0.853 | 14346.1 | 0.651 | 0.202 |
| 2018Q1 | 2,286,252 | 20,386 | 0.892 | 14735.1 | 0.645 | 0.247 |
| 2018Q2 | 2,333,915 | 19,275 | 0.826 | 14982.8 | 0.642 | 0.184 |
| 2018Q3 | 2,353,065 | 18,890 | 0.803 | 15251.1 | 0.648 | 0.155 |
| 2018Q4 | 2,411,479 | 19,243 | 0.798 | 15422.1 | 0.640 | 0.158 |
| 2019Q1 | 2,478,214 | 20,984 | 0.847 | 15542.2 | 0.627 | 0.220 |

## M3: observed vs. predicted default rate by calendar quarter

| quarter | at-risk loan-months | observed defaults | observed rate (%) | predicted defaults | predicted rate (%) | abs err (pp) |
|---|---|---|---|---|---|---|
| 2016Q1 | 1,407,297 | 9,318 | 0.662 | 7401.2 | 0.526 | 0.136 |
| 2016Q2 | 1,610,837 | 9,818 | 0.609 | 8321.9 | 0.517 | 0.093 |
| 2016Q3 | 1,814,049 | 11,370 | 0.627 | 9396.3 | 0.518 | 0.109 |
| 2016Q4 | 1,991,399 | 14,474 | 0.727 | 10364.6 | 0.520 | 0.206 |
| 2017Q1 | 2,079,649 | 18,027 | 0.867 | 11012.3 | 0.530 | 0.337 |
| 2017Q2 | 2,125,049 | 17,409 | 0.819 | 11211.1 | 0.528 | 0.292 |
| 2017Q3 | 2,162,931 | 18,029 | 0.834 | 11279.7 | 0.522 | 0.312 |
| 2017Q4 | 2,203,681 | 18,802 | 0.853 | 11236.9 | 0.510 | 0.343 |
| 2018Q1 | 2,286,252 | 20,386 | 0.892 | 11248.9 | 0.492 | 0.400 |
| 2018Q2 | 2,333,915 | 19,275 | 0.826 | 11157.5 | 0.478 | 0.348 |
| 2018Q3 | 2,353,065 | 18,890 | 0.803 | 11102.3 | 0.472 | 0.331 |
| 2018Q4 | 2,411,479 | 19,243 | 0.798 | 11005.5 | 0.456 | 0.342 |
| 2019Q1 | 2,478,214 | 20,984 | 0.847 | 10907.8 | 0.440 | 0.407 |
