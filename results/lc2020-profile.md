# 2020 file profile: go/no-go (structural facts only)

Source: Kaggle ethon0426, "Lending Club 2007-2020Q3" (`data/raw/lc2020/lending-club-20072020q1.zip`). No stated licence: same licence class as the main accepted file, aggregates-only rule applies. This report computes no default, charge-off, delinquency or hardship-by-status rate for 2019-2020; the 2020 pre-registration is not committed yet.

## Go/no-go
- `lc2020_go` = **1** (snapshot >= Jun-2020: True; id overlap >= 90%: True)

## Columns present vs the 2018Q4 accepted file
- 2020 file: 141 columns. 2018Q4 file: 151 columns. In both: 141.
- Only in the 2018Q4 file (10): debt_settlement_flag_date, desc, disbursement_method, member_id, sec_app_mths_since_last_major_derog, settlement_amount, settlement_date, settlement_percentage, settlement_status, settlement_term
- Only in the 2020 file (0): (none)

## Snapshot month
- max(last_pymnt_d) over all 2,925,493 rows: **Dec-2020** (month only; no payment amount or status is read for this figure).

## Id overlap (loans open at 2019-03)
- Loans open (censored, i.e. not yet charged off or fully paid) at the 2019-03 snapshot in the 2018Q4 file: 1,170,134.
- Of those, found by `id` in the 2020 file: 1,170,134 (100.00%).
- The matched-id list (id only, no status/date/outcome) is written to `data/processed/open_2019_matched_ids.parquet` for the 2020 prediction step (ecl.predict2020).

## Hardship fields
| field | null share |
|---|---|
| hardship_flag | 1.31% |
| hardship_type | 95.09% |
| hardship_reason | 95.09% |
| hardship_status | 95.09% |
| deferral_term | 95.09% |
| hardship_amount | 93.78% |
| hardship_start_date | 95.09% |
| hardship_end_date | 95.09% |
| payment_plan_start_date | 95.09% |
| hardship_length | 95.09% |
| hardship_dpd | 95.09% |
| hardship_loan_status | 95.10% |
| orig_projected_additional_accrued_interest | 93.87% |
| hardship_payoff_balance_amount | 93.78% |
| hardship_last_payment_amount | 93.78% |

Null share is over all rows, unconditional on `loan_status` or any other outcome column -- a missingness count, not a rate by outcome.
