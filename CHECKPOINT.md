# Checkpoint

Resume point for the next session. Newest state at the top. Read `README.md` first.

## 2026-12-08

Stage 1 shipped to GitHub (public), branch `main`.

### State

- Offline pipeline on 5,000 synthetic listings: pandera contract, features (installment PV, deflated target),
  LightGBM quantile q10/q50/q90, market flag, time split + unseen-compound split.
- `reports/baseline.md` reproduces exactly from `uv run python -m prv.train` (seed 42).
  Time split: MAPE vs fair 3.2%, flag accuracy 84.2% (naive 65.4%), q10-q90 coverage 67.8%.
  Unseen compounds: flag accuracy 42.0% (naive 68.2%), coverage 36.3%.
- 6 pytest tests pass; ruff check and format clean; CI runs both on push.
- README demo GIF: `docs/demo.gif`, rendered by `docs/demo/render.py` from `scripts/demo.py` output
  (no vhs on this machine). Re-render after any change to results.
- Repo: https://github.com/Mrwanawad/Price-Range-Valuation-using-LightGBM-pandas-pandera-Pydantic
- Windows note: `uv run pytest` fails with "uv trampoline failed to canonicalize script path"; use
  `uv run python -m pytest`.

### Next

1. Conformal calibration (MAPIE) on a later time window; target 80% coverage.
2. Comparables (k-NN) and an H3 area price index for unseen compounds.
3. SHAP reasons per flag; fair installment price.
4. FastAPI `/valuate` + Streamlit UI; MLflow tracking.
5. Real data behind `ListingSource` (portal terms first), dedup, compound name matching.
