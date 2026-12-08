# Property Price-Range Valuation (Egypt)

A fair cash price band (q10 / q50 / q90) for an Egyptian residential unit, plus a below / at / above market flag
for its listed price. Built for buyers, brokers and resale sellers who need to know whether an asking price is fair.

<p align="center"><img src="docs/demo.gif" width="100%" alt="Demo: the data contract rejects prices typed in thousands or per m2, an installment plan that looks 49% dearer is 14% cheaper in present value, inflation is deflated out of the target, the quantile band flags listings below, at or above market (including one miss near the 10% edge), and the unseen-compound split does worse than guessing" /></p>

[Architecture](architecture.md) · [Baseline report](reports/baseline.md)

## Problem

Egyptian listings are hard to compare. Prices are quoted as cash or as installment plans over 4-10 years, as a
total or per m2, and the same unit is listed by several brokers. Prices also drift about 2% a month with inflation,
so a price from last spring is not a price today. A single "fair price" number hides all of that; a band with an
honest interval and a clear flag is what a buyer can act on.

## Approach

```
listings (CSV, scraper behind ListingSource)
  -> pandera contract: types, ranges, price-per-m2 sanity band (catches total vs per-m2 and thousands mix-ups)
  -> features: price per m2, region, size band, delivery lag, ready vs off-plan,
     present value of the installment plan (22% annual discount, quarterly payments)
  -> target: log cash price per m2, deflated to a Jan 2025 base month (2%/month)
  -> LightGBM quantile models q10 / q50 / q90 (quantiles sorted to stop crossing)
  -> band in EGP (re-inflated to the listing month x size) + market flag:
     listed within +/-10% of q50 = at market
```

- **Time split first.** The test set is the last 20% of listing dates; random K-fold would leak future prices.
- **Unseen-compound split second.** Whole compounds held out, compound identity dropped: how the model prices a
  new launch from developer, location and unit attributes only.
- **Installment plans in present value**, so a 10-year plan and a cash price can be compared on one scale.
- **Synthetic seed** (`src/prv/seed.py`): 5,000 listings across New Cairo, Sheikh Zayed, 6th of October,
  North Coast and New Capital, with city price-per-m2 priors, a hidden premium per compound and developer,
  off-plan discounts, inflation drift and deliberate mispricing (about 10% sd plus heavy tails). Each listing
  keeps its hidden fair price, so the market flag has a ground truth to score against.

## Results

Synthetic seed, 5,000 listings, config [configs/baseline.yaml](configs/baseline.yaml). Reproduced from
`python -m prv.train` ([reports/baseline.md](reports/baseline.md)).

| Split | n test | MAPE vs listed | MAPE vs fair | q10-q90 coverage | Mean width | Flag accuracy | Always "at market" |
|---|---|---|---|---|---|---|---|
| Time (last 20% of dates) | 1,000 | 9.3% | 3.2% | 67.8% | 23.3% | 84.2% | 65.4% |
| Unseen compounds | 1,063 | 18.1% | 16.1% | 36.3% | 20.8% | 42.0% | 68.2% |

- On the time split the model recovers the hidden fair price within 3.2%, and the flag beats the naive
  "always at market" guess by 19 points (84.2% vs 65.4%).
- MAPE vs listed (9.3%) sits near the 10% mispricing noise built into the data, which is the floor for that metric.
- The q10-q90 band covers 67.8% against an 80% target: raw quantile models are under-calibrated.
- On unseen compounds the model fails: the flag is worse than the naive guess (42.0% vs 68.2%). Each compound
  carries a hidden premium (about 15% sd) that developer and location cannot explain. A new compound needs
  comparables or a geo price index, not more trees.

## Run

Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run python scripts/make_seed.py   # data/listings.csv, 5,000 synthetic listings
uv run python -m prv.train           # trains both splits, writes reports/baseline.md
uv run python -m pytest -q           # 6 tests: schema, installment PV, features, flag, smoke train
uv run python -m ruff check .
uv run python scripts/demo.py        # walk-through of the hard parts (contract, plan, inflation, band, splits)
```

`prv.train` builds the seed in memory if `data/listings.csv` is missing. Settings (discount rate, inflation,
quantiles, tolerance, LightGBM params) live in `configs/baseline.yaml`.

The GIF is rendered from the real output of `scripts/demo.py`: `python docs/demo/render.py` (Pillow, ffmpeg,
Windows fonts).

## Layout

```
configs/baseline.yaml   discount rate, monthly inflation, quantiles, at-market tolerance, LightGBM params
src/prv/schema.py       data contract: Pydantic row model + pandera frame schema
src/prv/seed.py         synthetic listings with city priors, compound/developer premiums, hidden fair price
src/prv/sources.py      ListingSource interface, CsvSource, portal scraper stub (not implemented)
src/prv/features.py     price per m2, region, size band, delivery lag, installment PV, deflated target
src/prv/model.py        time and compound splits, quantile LightGBM, price band, market flag, metrics
src/prv/train.py        runs both splits, writes reports/baseline.md
scripts/make_seed.py    writes data/listings.csv
scripts/demo.py         prints the five hard cases shown in the GIF
docs/demo/render.py     renders docs/demo.gif from scripts/demo.py output
tests/test_pipeline.py  pytest
```

## Limitations and next steps

1. **Synthetic data only.** Every number above comes from generated listings. Real listings (portal feeds,
   within their terms) need the scraper behind `ListingSource`, cross-broker dedup and Arabic/English compound
   name matching (rapidfuzz).
2. **Calibration.** Coverage is 67.8% against 80%. Next: conformal calibration (MAPIE) on a later time window.
3. **New compounds.** Unseen-compound pricing is not usable yet. Next: nearest comparables (k-NN on features)
   and an H3 area price index.
4. **Not built yet:** SHAP reasons per flag, fair installment price, MLflow tracking, FastAPI `/valuate`,
   Streamlit UI. The full target design is in [architecture.md](architecture.md).
