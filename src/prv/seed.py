"""Synthetic but realistic Egyptian listings so the pipeline runs offline.

Price per m2 priors are rough 2025 levels per city; each compound gets its own premium, and every
listing is mispriced around a hidden fair price so the below/at/above flag has a ground truth.
"""

import numpy as np
import pandas as pd

# city -> (base cash price per m2 EGP, centroid lat, lon, developers)
CITY_PRIORS = {
    "New Cairo": (
        70_000,
        30.03,
        31.47,
        ["Emaar Misr", "SODIC", "Hyde Park", "Mountain View", "La Vista"],
    ),
    "Sheikh Zayed": (62_000, 30.04, 30.98, ["Ora", "SODIC", "Emaar Misr", "Palm Hills"]),
    "6th of October": (
        45_000,
        29.97,
        30.94,
        ["Palm Hills", "Mountain View", "Tatweer Misr", "Misr Italia"],
    ),
    "North Coast": (
        95_000,
        30.95,
        28.80,
        ["Emaar Misr", "Ora", "La Vista", "Tatweer Misr", "Palm Hills"],
    ),
    "New Capital": (45_000, 30.02, 31.75, ["City Edge", "Misr Italia", "La Vista", "Hyde Park"]),
}
# unit type -> (price per m2 multiplier, bua range m2, bedroom range)
UNIT_TYPES = {
    "apartment": (1.00, (90, 220), (1, 4)),
    "duplex": (1.05, (180, 320), (3, 5)),
    "townhouse": (1.12, (180, 300), (3, 4)),
    "twin_house": (1.18, (240, 380), (3, 5)),
    "villa": (1.30, (300, 650), (4, 7)),
    "chalet": (1.00, (70, 160), (1, 3)),
}
FINISHING = {"core_shell": 0.85, "semi_finished": 0.93, "fully_finished": 1.0}
START = pd.Timestamp("2025-01-01")
MONTHS = 22  # listings from Jan 2025 to Oct 2026
MONTHLY_INFLATION = 0.02


def _compounds(rng):
    rows = []
    for city, (_, lat, lon, devs) in CITY_PRIORS.items():
        for i in range(8):
            dev = devs[i % len(devs)]
            rows.append(
                {
                    "compound": f"{dev.split()[0]} {city.split()[-1]} {i + 1}",
                    "developer": dev,
                    "city": city,
                    "premium": float(np.exp(rng.normal(0, 0.15))),
                    "lat": lat + rng.normal(0, 0.03),
                    "lon": lon + rng.normal(0, 0.03),
                }
            )
    return pd.DataFrame(rows)


def make_seed(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    comps = _compounds(rng)
    dev_premium = {d: float(np.exp(rng.normal(0, 0.08))) for d in comps.developer.unique()}
    c = comps.iloc[rng.integers(0, len(comps), n)].reset_index(drop=True)

    coast = c.city.eq("North Coast").to_numpy()
    types = np.where(
        coast,
        rng.choice(["chalet", "twin_house", "villa", "townhouse"], n, p=[0.6, 0.15, 0.1, 0.15]),
        rng.choice(
            ["apartment", "duplex", "townhouse", "twin_house", "villa"],
            n,
            p=[0.6, 0.12, 0.12, 0.1, 0.06],
        ),
    )
    ut = [UNIT_TYPES[t] for t in types]
    bua = np.array([rng.uniform(*u[1]) for u in ut]).round(0)
    beds = np.array([rng.integers(u[2][0], u[2][1] + 1) for u in ut])
    baths = np.clip(beds - rng.integers(0, 2, n), 1, None)
    finishing = rng.choice(list(FINISHING), n, p=[0.25, 0.35, 0.40])
    months = rng.integers(0, MONTHS, n)
    listing_date = START + pd.to_timedelta(months * 30 + rng.integers(0, 30, n), unit="D")
    delivery_year = listing_date.year.to_numpy() + rng.choice(
        [0, 1, 2, 3, 4, 5], n, p=[0.25, 0.15, 0.2, 0.2, 0.12, 0.08]
    )
    is_flat = np.isin(types, ["apartment", "duplex"])
    floor = np.where(is_flat, rng.integers(0, 10, n), 0)

    base = c.city.map(lambda x: CITY_PRIORS[x][0]).to_numpy()
    lag = delivery_year - listing_date.year.to_numpy()
    fair_ppm2 = (
        base
        * c.premium.to_numpy()
        * c.developer.map(dev_premium).to_numpy()
        * np.array([u[0] for u in ut])
        * pd.Series(finishing).map(FINISHING).to_numpy()
        * (1 - 0.04 * lag)  # off-plan discount per year to delivery
        * (1 + 0.01 * np.where(is_flat, np.minimum(floor, 6) - 2, 0))
        * (1 + MONTHLY_INFLATION) ** months
        * (1 - 0.0004 * (bua - 150)).clip(0.85, 1.05)  # bigger units cheaper per m2
    )
    fair_price = fair_ppm2 * bua
    # Listing mispricing vs fair value, with a few heavy tails (bad comps, distressed resales).
    mispricing = rng.normal(0, 0.10, n) + rng.choice([0, 0.25, -0.2], n, p=[0.94, 0.03, 0.03])
    cash_price = (fair_price * np.exp(mispricing)).round(-3)

    down = rng.choice([0.05, 0.10, 0.15, 0.20], n)
    years = rng.choice([4, 6, 7, 8, 10], n).astype(float)
    inst_price = (cash_price * (1 + 0.075 * years)).round(-3)
    no_plan = rng.random(n) < 0.15  # resale cash-only listings
    inst_price = np.where(no_plan, np.nan, inst_price)

    df = pd.DataFrame(
        {
            "compound": c.compound,
            "developer": c.developer,
            "city": c.city,
            "unit_type": types,
            "bedrooms": beds,
            "bathrooms": baths,
            "bua_m2": bua.astype(float),
            "finishing": finishing,
            "delivery_year": delivery_year,
            "floor": floor,
            "cash_price_egp": cash_price,
            "installment_price_egp": inst_price,
            "down_payment_pct": np.where(no_plan, np.nan, down),
            "installment_years": np.where(no_plan, np.nan, years),
            "lat": (c.lat + rng.normal(0, 0.004, n)).round(5),
            "lon": (c.lon + rng.normal(0, 0.004, n)).round(5),
            "listing_date": listing_date,
            "source_url": [f"synthetic://listing/{i}" for i in range(n)],
            # Ground truth only available in synthetic data; used to score the market flag.
            "fair_price_egp": fair_price.round(-3),
        }
    )
    return df
