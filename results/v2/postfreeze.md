# v2 post-freeze checks: the censor-mode refit vs. the frozen v1 result

k=6, 912,569 loans (the same frozen population the 2020 test used). v1 is the real, already-committed registered model; v2 is this run's refit under default_after_snapshot='censor' (validator finding C4). Illustrative, not bookable.

## (0) The 2020 comparison (aligned, k-dated -- validator finding C2), v1 vs v2

| series | target month | observed cutoff | predicted % | observed (aligned) % | gap (pp) |
|---|---|---|---|---|---|
| v1 | Jan-2020 | Jul-2019 | 9.89 | 5.89 | -4.00 |
| v1 | Mar-2020 | Sep-2019 | 11.71 | 7.18 | -4.53 |
| v1 | Jun-2020 | Dec-2019 | 14.17 | 8.69 | -5.48 |
| v1 | Sep-2020 | Mar-2020 | 16.30 | 9.92 | -6.38 |
| v2 | Jan-2020 | Jul-2019 | 7.52 | 5.89 | -1.63 |
| v2 | Mar-2020 | Sep-2019 | 8.85 | 7.18 | -1.68 |
| v2 | Jun-2020 | Dec-2019 | 10.66 | 8.69 | -1.97 |
| v2 | Sep-2020 | Mar-2020 | 12.21 | 9.92 | -2.30 |

## (a) The 2020 file's own as-of month (validator finding C1)

**current_last_pymnt** (status=Current, n=460,144):
  - May-2020: 439,804
  - Jun-2020: 15,497
  - Jul-2020: 3,720
  - Apr-2020: 937
  - Mar-2020: 161
  - other/missing (<100 combined): 25

**current_next_pymnt** (status=Current, n=460,144):
  - Jun-2020: 404,438
  - Jul-2020: 35,079
  - Aug-2020: 15,488
  - Sep-2020: 3,722
  - May-2020: 1,296
  - other/missing (<100 combined): 121

**current_last_credit_pull** (status=Current, n=460,144):
  - May-2020: 450,116
  - Mar-2020: 1,365
  - Nov-2019: 897
  - Apr-2020: 884
  - Jan-2020: 822
  - Jul-2019: 748

**fully_paid_last_pymnt** (status=Fully Paid, n=354,962):
  - Apr-2019: 32,867
  - Jul-2019: 30,297
  - May-2019: 28,300
  - Aug-2019: 25,720
  - Jun-2019: 25,103
  - Oct-2019: 25,096

## (b) Pre-COVID calibration: predicted vs. observed 12-month default, by grade and by vintage

**v1, by_grade**:
| group | n_loans | predicted % | observed (aligned) % | gap (pp) |
|---|---|---|---|---|
| A | 197,834 | 4.27 | 2.43 | -1.84 |
| B | 270,455 | 8.40 | 5.32 | -3.09 |
| C | 267,730 | 13.55 | 8.38 | -5.18 |
| D | 122,767 | 19.26 | 11.84 | -7.41 |
| E | 41,447 | 23.60 | 14.33 | -9.26 |
| F | 9,494 | 30.17 | 17.14 | -13.02 |
| G | 2,842 | 36.23 | 20.18 | -16.05 |

**v1, by_vintage**:
| group | n_loans | predicted % | observed (aligned) % | gap (pp) |
|---|---|---|---|---|
| 2014 | 12,526 | 4.65 | 4.20 | -0.45 |
| 2015 | 45,549 | 11.66 | 6.57 | -5.09 |
| 2016 | 141,302 | 10.97 | 6.79 | -4.18 |
| 2017 | 274,258 | 11.84 | 7.96 | -3.88 |
| 2018 | 438,924 | 12.11 | 7.02 | -5.08 |

**v2, by_grade**:
| group | n_loans | predicted % | observed (aligned) % | gap (pp) |
|---|---|---|---|---|
| A | 197,834 | 2.98 | 2.43 | -0.55 |
| B | 270,455 | 6.16 | 5.32 | -0.85 |
| C | 267,730 | 10.29 | 8.38 | -1.92 |
| D | 122,767 | 14.62 | 11.84 | -2.77 |
| E | 41,447 | 18.86 | 14.33 | -4.53 |
| F | 9,494 | 24.89 | 17.14 | -7.75 |
| G | 2,842 | 30.76 | 20.18 | -10.58 |

**v2, by_vintage**:
| group | n_loans | predicted % | observed (aligned) % | gap (pp) |
|---|---|---|---|---|
| 2014 | 12,526 | 4.09 | 4.20 | +0.11 |
| 2015 | 45,549 | 10.22 | 6.57 | -3.65 |
| 2016 | 141,302 | 9.56 | 6.79 | -2.77 |
| 2017 | 274,258 | 9.90 | 7.96 | -1.94 |
| 2018 | 438,924 | 8.02 | 7.02 | -0.99 |

## (c) A13 signed error (predicted - observed), with and without 2019Q1 (validator finding M1)

| series | model | with 2019Q1 (pp) | without 2019Q1 (pp) |
|---|---|---|---|
| v1 | M0 | -0.155 | -0.114 |
| v1 | M2 | -0.225 | -0.171 |
| v1 | M3 | -0.345 | -0.284 |
| v2 | M0 | -0.116 | -0.114 |
| v2 | M2 | -0.175 | -0.171 |
| v2 | M3 | -0.295 | -0.284 |

## (d) Coverage: how much of the open book G1/A13 ever tested (validator finding C3)

G1 tests only vintages [2014, 2015], 36-month term. Share of the open book in those vintages: 6.36% by count.
Share of the open book in vintage 2017/2018 (the book's actual majority): 78.15% by count, 77.18% by funded amount -- G1 never tests this vintage's own PD spine.
A13's calendar prediction window covers 100.00% of vintage 2017/2018's loan-months in the aggregate portfolio sum -- a weaker claim than a vintage-specific backtest (A13 is not split by vintage).

Written by `python -m ecl.v2 run` on 2026-06-28.
