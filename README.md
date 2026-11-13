# Property Price-Range Valuation (Egypt)

Fair cash price band per unit (q10/q50/q90) with a below / at / above market flag.
Design: [architecture.md](architecture.md). Stage 1 runs fully offline on synthetic data.

## Run

```bash
uv sync
uv run python scripts/make_seed.py   # writes data/listings.csv (5k synthetic listings)
uv run python -m prv.train           # trains baseline, writes reports/baseline.md
uv run pytest
```

## Layout

- `src/prv/schema.py`: data contract (Pydantic row model + pandera frame schema)
- `src/prv/seed.py`: synthetic listings with city price-per-m2 priors (New Cairo, Sheikh Zayed,
  6th of October, North Coast, New Capital)
- `src/prv/sources.py`: `ListingSource` interface, CSV source, scraper stub (not implemented)
- `src/prv/features.py`: price per m2, region and size band, delivery lag, installment present value,
  inflation-deflated target
- `src/prv/model.py`: LightGBM quantile models, market flag, metrics
- `src/prv/train.py`: time split + unseen-compound split, report
- `configs/baseline.yaml`: discount rate, inflation, quantiles, tolerance, LightGBM params

## Next

MAPIE conformal calibration, SHAP reasons, comparables, MLflow, FastAPI `/valuate`, Streamlit.
