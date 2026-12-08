"""Walk through the hard parts of the pipeline on real code: uv run python scripts/demo.py [step]

Steps: contract, plan, inflation, band, splits (default: all).
"""

import sys

import numpy as np
import pandas as pd
import pandera.errors as pe

from prv.config import ROOT, load_config
from prv.features import build_features, installment_pv, price_index
from prv.model import FLAGS, fit_quantiles, market_flag, predict_band, time_split
from prv.schema import validate
from prv.seed import make_seed

CFG = load_config()
UNIT = {
    "compound": "Palm October 3",
    "developer": "Palm Hills",
    "city": "6th of October",
    "unit_type": "apartment",
    "bedrooms": 3,
    "bathrooms": 2,
    "bua_m2": 150.0,
    "finishing": "semi_finished",
    "delivery_year": 2028,
    "floor": 3,
    "installment_price_egp": None,
    "down_payment_pct": None,
    "installment_years": None,
    "lat": 29.97,
    "lon": 30.94,
    "listing_date": "2026-03-01",
    "source_url": None,
}


def egp(x: float) -> str:
    return f"{x / 1e6:.2f}M EGP"


def contract() -> None:
    print("1. Same unit, three brokers, three ways to write the price")
    for broker, price, meaning in [
        ("A", 9_450_000, "total, in EGP"),
        ("B", 9_450, "total, in thousands"),
        ("C", 63_000, "per m2, typed as total"),
    ]:
        row = pd.DataFrame([{**UNIT, "cash_price_egp": float(price)}])
        try:
            validate(row)
            verdict = "ok       accepted"
        except pe.SchemaErrors:
            verdict = "REJECTED price/m2 outside 5k-500k"
        print(
            f"   broker {broker}  {price:>11,}  {'(' + meaning + ')':<24} {price / 150:>9,.0f}/m2  {verdict}"
        )


def plan() -> None:
    print("2. Cash price or installment price?")
    cash, total, down, years = 9_450_000, 14_120_000, 0.10, 7
    pv = float(installment_pv(total, down, years, CFG["discount_rate"]))
    print(f"   cash today            {egp(cash):>11}")
    print(f"   plan, sticker         {egp(total):>11}  ({down:.0%} down, {years} years quarterly)")
    print(
        f"   plan, present value   {egp(pv):>11}  (discounted at {CFG['discount_rate']:.0%} a year)"
    )
    print(
        f"   sticker says plan is +{total / cash - 1:.0%}; in present value it is {pv / cash - 1:+.0%}"
    )


def inflation() -> None:
    print("3. Prices drift ~2% a month: deflate before training")
    old, new = "2025-01-15", "2026-10-15"
    p_old = 6_000_000
    idx = price_index(pd.Series([old, new]), CFG["monthly_inflation"])
    p_new = p_old * idx[1] / idx[0]
    print(f"   same unit, {old}   {egp(p_old)}")
    print(f"   same unit, {new}   {egp(p_new)}   nominal {p_new / p_old - 1:+.0%}")
    print(f"   deflated to Jan 2025:   {egp(p_old / idx[0])} vs {egp(p_new / idx[1])}   real +0%")


def band() -> None:
    print("4. Quantile band and market flag (time split, last 20% of dates)")
    df = build_features(make_seed(CFG["n_rows"], CFG["seed"]))
    train, test = time_split(df, CFG["test_fraction"])
    b = predict_band(fit_quantiles(train, CFG["quantiles"], CFG["lgbm"]), test)
    tol = CFG["at_market_tolerance"]
    pred = market_flag(test["cash_price_egp"], b["q50"], tol)
    truth = market_flag(test["cash_price_egp"], test["fair_price_egp"], tol)
    print(f"   {'listed':>6}  {'q10':>7} {'q50':>7} {'q90':>7}   {'flag':<6}  {'truth':<6}")
    rng = np.random.default_rng(7)
    picks = [rng.choice(np.flatnonzero((truth == f) & (pred == f))) for f in FLAGS]
    picks.append(rng.choice(np.flatnonzero(pred != truth)))  # one miss: near the +/-10% edge
    for i in picks:
        q = b.iloc[i] / 1e6
        mark = "ok" if pred[i] == truth[i] else "miss"
        print(
            f"   {test['cash_price_egp'].iloc[i] / 1e6:5.2f}M  {q['q10']:6.2f}M {q['q50']:6.2f}M "
            f"{q['q90']:6.2f}M   {pred[i]:<6}  {truth[i]:<6} {mark}"
        )
    print(
        f"   flag accuracy {np.mean(pred == truth):.1%}   vs always 'at': {np.mean(truth == 'at'):.1%}"
    )


def splits() -> None:
    print("5. Two splits, two stories (reports/baseline.md)")
    print("   split                     MAPE vs fair  coverage  flag acc  always 'at'")
    for line in (ROOT / "reports" / "baseline.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) == 8 and cells[1].isdigit():
            name, _, _, fair, cov, _, acc, naive = cells
            note = "  <- worse than guessing" if float(acc[:-1]) < float(naive[:-1]) else ""
            print(f"   {name:<25} {fair:>12}  {cov:>8}  {acc:>8}  {naive:>11}{note}")
    print("   a new compound's premium is invisible to the model: needs comps or a geo index")


STEPS = {"contract": contract, "plan": plan, "inflation": inflation, "band": band, "splits": splits}

if __name__ == "__main__":
    for name in sys.argv[1:] or STEPS:
        STEPS[name]()
        print()
