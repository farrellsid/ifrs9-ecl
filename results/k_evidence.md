# A1: k evidence and D9 trigger (b)

## Rule (plans/preregistration.md §2.1)

Among non-settled charge-offs, gap = SNAPSHOT (Mar-2019) minus the last-payment month. k = (smallest gap at which the share with recoveries > 0 exceeds 20%) - 1. This is fixed once, before any model is fitted; the sensitivity run uses the other value in {5, 6}, which is not a retry.

## Table: gap (months since last payment) vs. share with recoveries > 0

| gap | n loans | share with recoveries > 0 |
|---|---|---|
| 0-1 | 338 | 2.7% |
| 2 | 737 | 3.5% |
| 3 | 915 | 6.3% |
| 4 | 2302 | 5.4% |
| 5 | 6490 | 3.8% |
| 6 | 5445 | 6.4% |
| 7 | 6416 | 22.1% |
| 8 | 5866 | 55.3% |
| 9 | 5618 | 57.0% |
| 10 | 5386 | 58.6% |
| 11 | 4853 | 58.6% |
| 12 | 5514 | 58.9% |
| 13 | 4274 | 59.1% |
| 14 | 5582 | 60.8% |
| 15 | 4849 | 60.7% |
| 16 | 5347 | 63.4% |
| 17 | 5648 | 66.1% |
| 18 | 5381 | 67.4% |
| 19 | 6038 | 67.4% |
| 20 | 5551 | 67.0% |
| 21 | 5663 | 64.6% |
| 22 | 5372 | 67.4% |
| 23 | 4879 | 67.5% |
| 24 | 5889 | 67.1% |
| 25 | 4231 | 66.8% |
| 26 | 5177 | 68.1% |
| 27 | 5069 | 74.2% |
| 28 | 4911 | 75.8% |
| 29 | 5415 | 74.0% |
| 30 | 5563 | 73.2% |
| 31 | 5315 | 74.9% |
| 32 | 5247 | 76.4% |
| 33 | 5054 | 76.1% |
| 34 | 4425 | 77.5% |
| 35 | 3675 | 76.1% |
| 36 | 4109 | 76.6% |
| 37 | 3188 | 74.7% |
| 38 | 2972 | 75.9% |
| 39 | 3091 | 78.0% |
| 40 | 2673 | 78.1% |
| 41 | 3204 | 74.6% |
| 42 | 2907 | 79.4% |
| 43 | 2797 | 80.1% |
| 44 | 2966 | 80.4% |
| 45 | 2450 | 82.5% |
| 46 | 2198 | 81.4% |
| 47 | 2053 | 79.4% |
| 48 | 1990 | 79.0% |
| 49 | 1524 | 80.7% |
| 50 | 1582 | 80.5% |
| 51 | 1590 | 82.1% |
| 52 | 1328 | 85.1% |
| 53 | 1664 | 85.3% |
| 54 | 1488 | 86.3% |
| 55 | 1377 | 87.4% |
| 56 | 1298 | 89.4% |
| 57 | 1182 | 88.2% |
| 58 | 1006 | 88.2% |
| 59 | 911 | 90.7% |
| 60 | 910 | 90.2% |
| 61 | 718 | 94.8% |
| 62 | 845 | 94.0% |
| 63 | 698 | 96.6% |
| 64 | 622 | 95.3% |
| 65 | 794 | 96.2% |
| 66 | 696 | 96.7% |
| 67 | 620 | 97.6% |
| 68 | 589 | 98.1% |
| 69 | 474 | 98.3% |
| 70 | 460 | 98.9% |
| 71 | 413 | 98.5% |
| 72 | 353 | 99.2% |
| 73 | 319 | 100.0% |
| 74 | 336 | 99.1% |
| 75 | 291 | 99.7% |
| 76 | 294 | 100.0% |
| 77 | 326 | 100.0% |
| 78 | 257 | 100.0% |
| 79 | 246 | 100.0% |
| 80 | 230 | 100.0% |
| 81 | 205 | 100.0% |
| 82 | 164 | 99.4% |
| 83 | 147 | 100.0% |
| 84 | 151 | 100.0% |
| 85 | 156 | 100.0% |
| 86 | 126 | 100.0% |
| 87 | 135 | 100.0% |
| 88-89 | 233 | 100.0% |
| 90 | 125 | 100.0% |
| 91 | 117 | 99.1% |
| 92 | 107 | 100.0% |
| 93-94 | 183 | 100.0% |
| 95-96 | 159 | 100.0% |
| 97-98 | 108 | 100.0% |
| 99-100 | 137 | 99.3% |
| 101-102 | 141 | 100.0% |
| 103-104 | 116 | 100.0% |
| 105-107 | 143 | 100.0% |
| 108-110 | 134 | 98.5% |
| 111-113 | 114 | 100.0% |
| 114-117 | 129 | 99.2% |
| 118-121 | 120 | 94.2% |
| 122-135 | 208 | 97.1% |

Gap rows with fewer than 100 loans on their own are merged with their neighbours into a gap-range bin (publishing rule); the gaps that decide k (5-9) each clear the threshold alone and are never merged.

## Result

- **k = 6**
- other (sensitivity) value: 5

## D9 trigger (b): undatable charge-offs (plan §2.3(b))

- charge-offs that §2.2's dating rules (settled min, or last payment) cannot resolve, forcing the issue-date fallback: **2241** of **269360** charge-offs = **0.83%**
  - of which settled with both dates missing: 0
  - of which unsettled with no payment at all: 2241
- 5% trigger threshold: not fired

## Plan §6 must-verify items checkable from this data

| item | status | note |
|---|---|---|
| A1 recovery-gap table fixing k | verified-from-data | table above, computed directly from recoveries and last_pymnt_m; k=6 |
| LC charge-off convention (120-150 days past due) | unverified | the 120/150-day policy threshold is LendingClub's stated servicing convention, not a column in this file; cannot be checked from the data alone. Not confirmed against LC's published policy. |
| debt_settlement_flag_date vs. default timing | verified-from-data | among settled charge-offs with both dates present (month resolution, not day), settle_flag_m is on or after last_pymnt_m in 88.3% of cases, median 8 months after. This confirms the direction §2.2's min(last_pymnt, settle_flag_m) rule assumes. |
| last_credit_pull_d timing for the refreshed-FICO rule | unverified | out of scope for the k evidence (A21/refreshed-FICO is handled in ecl.engine); last_credit_pull_d is not loaded by ecl.data.load_loans yet |
