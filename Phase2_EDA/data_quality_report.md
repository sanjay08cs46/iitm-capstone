# Data Quality Report

## Dataset Overview
| File | Rows | Columns |
|---|---|---|
| patients.csv | 5,000 | 7 |
| visits.csv | 25,000 | 8 |
| billing.csv | 25,000 | 7 |

## Referential Integrity
All checks pass: no orphan visits, no orphan billing, no duplicate patient IDs, 100% insurer coverage.

## Missing Values
- `approved_amount`: 1,318 missing (5.27%) — concentrated in Rejected claims (semantic, not random)
- `payment_days`: 790 missing (3.16%) — concentrated in Pending/Rejected claims
- Treatment: both fields excluded from model features (post-outcome leakage)

## Outliers
- `billed_amount`, `payment_days`, `length_of_stay_hours` have plausible extremes (ICU/surgical cases)
- Treatment: capped at IQR fences to prevent model distortion without removing real signal
