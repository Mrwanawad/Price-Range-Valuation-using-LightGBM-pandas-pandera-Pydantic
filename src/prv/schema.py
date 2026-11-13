"""Data contract for one Egyptian property listing (row-level Pydantic + frame-level pandera)."""

from datetime import date

import pandera.pandas as pa
from pydantic import BaseModel, Field

CITIES = ["New Cairo", "Sheikh Zayed", "6th of October", "North Coast", "New Capital"]
UNIT_TYPES = ["apartment", "duplex", "townhouse", "twin_house", "villa", "chalet"]
FINISHING = ["core_shell", "semi_finished", "fully_finished"]


class Listing(BaseModel):
    compound: str
    developer: str
    city: str
    unit_type: str
    bedrooms: int = Field(ge=0, le=10)
    bathrooms: int = Field(ge=1, le=10)
    bua_m2: float = Field(gt=20, le=2000)
    finishing: str
    delivery_year: int = Field(ge=2000, le=2040)
    floor: int = Field(ge=-1, le=60)
    cash_price_egp: float = Field(gt=0)
    installment_price_egp: float | None = Field(default=None, gt=0)
    down_payment_pct: float | None = Field(default=None, ge=0, le=1)
    installment_years: int | None = Field(default=None, ge=0, le=15)
    lat: float | None = Field(default=None, ge=22, le=32)
    lon: float | None = Field(default=None, ge=24, le=37)
    listing_date: date
    source_url: str | None = None


ListingFrame = pa.DataFrameSchema(
    {
        "compound": pa.Column(str),
        "developer": pa.Column(str),
        "city": pa.Column(str, pa.Check.isin(CITIES)),
        "unit_type": pa.Column(str, pa.Check.isin(UNIT_TYPES)),
        "bedrooms": pa.Column(int, pa.Check.in_range(0, 10)),
        "bathrooms": pa.Column(int, pa.Check.in_range(1, 10)),
        "bua_m2": pa.Column(float, pa.Check.in_range(20, 2000)),
        "finishing": pa.Column(str, pa.Check.isin(FINISHING)),
        "delivery_year": pa.Column(int, pa.Check.in_range(2000, 2040)),
        "floor": pa.Column(int, pa.Check.in_range(-1, 60)),
        # Sanity band on price per m2 catches unit mix-ups (total vs per-m2, thousands vs units).
        "cash_price_egp": pa.Column(float, pa.Check.gt(0)),
        "installment_price_egp": pa.Column(float, pa.Check.gt(0), nullable=True),
        "down_payment_pct": pa.Column(float, pa.Check.in_range(0, 1), nullable=True),
        "installment_years": pa.Column(float, pa.Check.in_range(0, 15), nullable=True),
        "lat": pa.Column(float, pa.Check.in_range(22, 32), nullable=True),
        "lon": pa.Column(float, pa.Check.in_range(24, 37), nullable=True),
        "listing_date": pa.Column("datetime64[ns]"),
        "source_url": pa.Column(str, nullable=True),
    },
    checks=pa.Check(
        lambda d: (d["cash_price_egp"] / d["bua_m2"]).between(5_000, 500_000),
        error="price per m2 outside 5k-500k EGP",
    ),
    coerce=True,
    strict=False,
)


def validate(df):
    return ListingFrame.validate(df, lazy=True)
