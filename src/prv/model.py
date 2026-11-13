"""Baseline: LightGBM quantile regression on deflated log price per m2, plus a market flag."""

import lightgbm as lgb
import numpy as np
import pandas as pd

from prv.features import FEATURES

FLAGS = np.array(["below", "at", "above"])


def time_split(df: pd.DataFrame, test_fraction: float):
    cut = df["listing_date"].quantile(1 - test_fraction)
    return df[df["listing_date"] < cut], df[df["listing_date"] >= cut]


def compound_split(df: pd.DataFrame, test_fraction: float, seed: int = 42):
    comps = df["compound"].astype(str).unique()
    rng = np.random.default_rng(seed)
    test = set(rng.choice(comps, int(len(comps) * test_fraction), replace=False))
    mask = df["compound"].astype(str).isin(test)
    return df[~mask], df[mask]


def fit_quantiles(train: pd.DataFrame, quantiles, params: dict, features=FEATURES) -> dict:
    features = list(features)
    return {
        q: lgb.LGBMRegressor(objective="quantile", alpha=q, **params).fit(
            train[features], train["target"]
        )
        for q in quantiles
    }


def predict_band(models: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Predicted cash price band in EGP. Quantiles are sorted to remove crossing."""
    qs = sorted(models)
    feats = list(models[qs[0]].feature_name_)
    logp = np.sort(np.column_stack([models[q].predict(df[feats]) for q in qs]), axis=1)
    scale = (df["price_index"] * df["bua_m2"]).to_numpy()[:, None]
    cols = [f"q{round(q * 100)}" for q in qs]
    return pd.DataFrame(np.exp(logp) * scale, index=df.index, columns=cols)


def market_flag(listed, fair, tolerance: float) -> np.ndarray:
    ratio = np.asarray(listed, dtype=float) / np.asarray(fair, dtype=float)
    return FLAGS[np.where(ratio < 1 - tolerance, 0, np.where(ratio > 1 + tolerance, 2, 1))]


def evaluate(test: pd.DataFrame, band: pd.DataFrame, tolerance: float) -> dict:
    y = test["cash_price_egp"].to_numpy()
    lo, mid, hi = band.iloc[:, 0].to_numpy(), band["q50"].to_numpy(), band.iloc[:, -1].to_numpy()
    m = {
        "n_test": len(test),
        "mape_listed": float(np.mean(np.abs(mid - y) / y)),
        "coverage_q10_q90": float(np.mean((y >= lo) & (y <= hi))),
        "mean_rel_width": float(np.mean((hi - lo) / mid)),
    }
    if "fair_price_egp" in test:  # ground truth exists only in synthetic data
        fair = test["fair_price_egp"].to_numpy()
        truth = market_flag(y, fair, tolerance)
        m["mape_fair"] = float(np.mean(np.abs(mid - fair) / fair))
        m["band_accuracy"] = float(np.mean(truth == market_flag(y, mid, tolerance)))
        m["band_accuracy_naive"] = float(np.mean(truth == "at"))
    return m
