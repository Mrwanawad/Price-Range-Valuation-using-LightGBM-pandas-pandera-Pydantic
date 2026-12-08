"""Feature pipeline: price per m2, area grouping, delivery lag, installment present value."""

import numpy as np
import pandas as pd

REGION = {
    "New Cairo": "East Cairo",
    "New Capital": "East Cairo",
    "Sheikh Zayed": "West Cairo",
    "6th of October": "West Cairo",
    "North Coast": "Coast",
}
CATEGORICAL = ["compound", "developer", "city", "region", "unit_type", "finishing", "size_band"]
NUMERIC = [
    "bedrooms",
    "bathrooms",
    "bua_m2",
    "floor",
    "delivery_lag_years",
    "is_ready",
    "lat",
    "lon",
]
FEATURES = CATEGORICAL + NUMERIC
BASE_MONTH = pd.Timestamp("2025-01-01")


def installment_pv(price, down_pct, years, annual_rate: float) -> np.ndarray:
    """Present value of a plan: down payment now, rest in equal quarterly installments."""
    price, down_pct, years = (np.asarray(x, dtype=float) for x in (price, down_pct, years))
    n = years * 4
    r = (1 + annual_rate) ** 0.25 - 1
    safe_n = np.where(n > 0, n, 1)
    if r == 0:
        return price.copy()
    annuity = np.where(n > 0, (1 - (1 + r) ** -safe_n) / (r * safe_n), 1.0)
    return price * (down_pct + (1 - down_pct) * annuity)


def months_since_base(dates: pd.Series) -> np.ndarray:
    d = pd.to_datetime(dates)
    return ((d.dt.year - BASE_MONTH.year) * 12 + d.dt.month - BASE_MONTH.month).to_numpy()


def price_index(dates: pd.Series, monthly_inflation: float) -> np.ndarray:
    return (1 + monthly_inflation) ** months_since_base(dates)


def build_features(
    df: pd.DataFrame, discount_rate: float = 0.22, monthly_inflation: float = 0.02
) -> pd.DataFrame:
    out = df.copy()
    out["price_per_m2"] = out["cash_price_egp"] / out["bua_m2"]
    out["region"] = out["city"].map(REGION).fillna("Other")
    out["size_band"] = pd.cut(
        out["bua_m2"],
        [0, 100, 150, 200, 300, np.inf],
        labels=["<100", "100-150", "150-200", "200-300", "300+"],
    ).astype(str)
    listing_year = pd.to_datetime(out["listing_date"]).dt.year
    out["delivery_lag_years"] = (out["delivery_year"] - listing_year).clip(lower=0)
    out["is_ready"] = (out["delivery_lag_years"] == 0).astype(int)
    has_plan = out["installment_price_egp"].notna()
    out["installment_pv_egp"] = np.where(
        has_plan,
        installment_pv(
            out["installment_price_egp"].fillna(0),
            out["down_payment_pct"].fillna(0),
            out["installment_years"].fillna(0),
            discount_rate,
        ),
        np.nan,
    )
    # > 1 means the plan costs more than paying cash today in present-value terms.
    out["installment_pv_ratio"] = out["installment_pv_egp"] / out["cash_price_egp"]
    # Target: log price per m2 deflated to the base month, so a time split needs no extrapolation.
    out["price_index"] = price_index(out["listing_date"], monthly_inflation)
    out["target"] = np.log(out["price_per_m2"] / out["price_index"])
    for col in CATEGORICAL:
        out[col] = out[col].astype("category")
    return out
