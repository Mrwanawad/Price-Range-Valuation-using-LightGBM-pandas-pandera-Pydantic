# Property Price-Range Valuation — Architecture

## Scenario
Buyers, brokers, and resale sellers need a fair price for a unit. Listings mix cash and installment prices, total vs. per-m² prices, duplicates across brokers, and inflation-driven drift. The system predicts a fair cash and installment price band with an uncertainty interval and flags each listing as below / at / above market.

## Input
- Unit attributes: compound, developer, area/district, unit type, size (m²), bedrooms, bathrooms, floor, view, finishing level, delivery date / ready-to-move, amenities.
- Price info: listed price, price type (cash / installment), down payment %, installment years.
- Location: coordinates or district.
- Time: listing date (for inflation adjustment).

## Output
- Fair price band (cash) + fair installment-equivalent price.
- Prediction interval (e.g. 80/90% coverage).
- Market flag: below / at / above market, with SHAP reasons.
- Comparable units list.

## Architecture

```
 Raw listings (CSV / DB)
        |
        v
 [Validation]  pandera: types, ranges, units
        |
        v
 [Cleaning]  normalize Arabic/English compound names (rapidfuzz), dedup cross-broker
             listings, convert per-m² <-> total, separate cash vs. installment,
             present-value conversion of installment plans, inflation index adjustment,
             outlier handling
        |
        v
 [Geo features]  geopandas + H3 cells: distance to hubs, area price index, neighbor stats
        |
        v
 [Modeling]  baselines (median by area) -> CatBoost / LightGBM / XGBoost regression
             + ordinal price-band classifier; Optuna; time-based CV
        |
        v
 [Uncertainty]  MAPIE conformal prediction intervals
        |
        v
 [Explainability]  SHAP per prediction; nearest comparables (k-NN on features)
        |
        v
 [Serving]  FastAPI /valuate ; Streamlit UI ; MLflow registry
```

## Tools Used
- Data: pandas, polars, NumPy, pandera, rapidfuzz
- Geo: geopandas, h3, shapely
- EDA: ydata-profiling, Matplotlib, Seaborn, Plotly Express
- ML: scikit-learn, CatBoost, LightGBM, XGBoost, mord (ordinal), Optuna
- Uncertainty: MAPIE
- Explainability: SHAP
- MLOps: MLflow, Evidently, Docker, GitHub Actions
- Serving & UI: FastAPI, Streamlit
- Quality: pytest, ruff

## Tools Not Used (and why)
- Deep learning: tabular data; boosting is stronger and explainable.
- Random K-fold: prices drift with inflation; time-based split only.
- LLM price prediction: unreliable numerics; LLM only optional for parsing listing text.

## Methodologies
- Present-value normalization of installment prices (discount rate parameter).
- Inflation-adjusted targets; time-aware validation.
- Conformal intervals for calibrated uncertainty.

## Evaluation Metrics
- MAE, MAPE, RMSE on cash price; band accuracy (ordinal), quadratic weighted kappa.
- Prediction interval coverage and width.
- Slice metrics by area, unit type, ready vs. off-plan.
- Business: broker agreement rate with valuation.

## Production Monitoring
- Price drift per area (inflation shocks), feature drift (Evidently).
- Residual trend by area/month; interval coverage over time.
- Retrain monthly or when MAPE exceeds threshold.

## Deployment Plan
- Streamlit Community Cloud: valuation form, band + interval, SHAP reasons, comparables, area price map.
