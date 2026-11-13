import numpy as np
import pandas as pd
import pandera.errors as pe
import pytest

from prv.config import load_config
from prv.features import build_features, installment_pv
from prv.model import market_flag
from prv.schema import Listing, validate
from prv.seed import make_seed
from prv.train import run


@pytest.fixture(scope="module")
def seed_df():
    return make_seed(600, seed=1)


def test_seed_passes_schema(seed_df):
    out = validate(seed_df)
    assert len(out) == 600
    row = out.iloc[0].to_dict()
    row = {k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in row.items()}
    Listing(**row)


def test_schema_rejects_bad_price_per_m2(seed_df):
    bad = seed_df.copy()
    bad.loc[0, "cash_price_egp"] = 10.0  # total entered in thousands, say
    with pytest.raises(pe.SchemaErrors):
        validate(bad)


def test_installment_pv():
    # Cash-only (no installments) equals the price; any plan with positive rate is worth less.
    assert installment_pv(100.0, 1.0, 0, 0.22) == pytest.approx(100.0)
    assert installment_pv(100.0, 0.1, 8, 0.0) == pytest.approx(100.0)
    assert installment_pv(100.0, 0.1, 8, 0.22) < 60


def test_features(seed_df):
    f = build_features(seed_df)
    assert (f["price_per_m2"] > 0).all()
    assert (f["delivery_lag_years"] >= 0).all()
    assert set(f["region"].astype(str)) <= {"East Cairo", "West Cairo", "Coast"}
    assert f["target"].notna().all()
    plan = f["installment_price_egp"].notna()
    assert f.loc[plan, "installment_pv_egp"].notna().all()
    assert f.loc[~plan, "installment_pv_egp"].isna().all()


def test_market_flag():
    flags = market_flag([80, 100, 125], [100, 100, 100], 0.10)
    assert list(flags) == ["below", "at", "above"]


def test_smoke_train(seed_df):
    cfg = load_config()
    cfg["lgbm"] = {**cfg["lgbm"], "n_estimators": 50}
    res = run(cfg, seed_df)
    for m in res.values():
        assert 0 <= m["coverage_q10_q90"] <= 1
        assert m["mape_listed"] < 1
    assert isinstance(res, dict) and len(res) == 2
    assert pd.notna(next(iter(res.values()))["band_accuracy"])
