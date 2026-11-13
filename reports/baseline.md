# Baseline: LightGBM quantile regression

Data: synthetic seed (`scripts/make_seed.py`, 5k listings, 5 cities).
Target: log cash price per m2, deflated by 2% per month.
Quantiles q10/q50/q90. Market flag: listed price vs q50, within +/-10% = at market.

| split | n test | MAPE vs listed | MAPE vs fair | q10-q90 coverage | mean width | band acc | naive band acc |
|---|---|---|---|---|---|---|---|
| time (last 20% of dates) | 1000 | 9.3% | 3.2% | 67.8% | 23.3% | 84.2% | 65.4% |
| unseen compounds | 1063 | 28.0% | 26.5% | 12.5% | 15.4% | 29.8% | 68.2% |

Notes

- MAPE vs listed includes the deliberate listing mispricing (about 10% sd).
  MAPE vs fair uses the hidden synthetic fair price, which real data does not have.
- Coverage target is 80%. Raw quantile models are not calibrated; MAPIE conformal is next.
- Naive band acc = always predicting at market.
- Time split is the primary one (architecture.md: prices drift, no random K-fold).
- MLflow logging skipped in stage 1.
