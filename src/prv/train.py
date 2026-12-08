"""Train the baseline on both splits and write reports/baseline.md."""

from pathlib import Path

import pandas as pd

from prv.config import ROOT, load_config
from prv.features import FEATURES, build_features
from prv.model import compound_split, evaluate, fit_quantiles, predict_band, time_split
from prv.schema import validate
from prv.seed import make_seed


def load_data(cfg: dict) -> pd.DataFrame:
    path = ROOT / cfg["data_path"]
    if path.exists():
        return pd.read_csv(path, parse_dates=["listing_date"])
    return make_seed(cfg["n_rows"], cfg["seed"])


def run(cfg: dict, df: pd.DataFrame | None = None) -> dict:
    df = load_data(cfg) if df is None else df
    df = build_features(validate(df), cfg["discount_rate"], cfg["monthly_inflation"])
    splits = {
        "time (last 20% of dates)": time_split(df, cfg["test_fraction"]),
        "unseen compounds": compound_split(df, cfg["test_fraction"], cfg["seed"]),
    }
    results = {}
    for name, (train, test) in splits.items():
        # Compound identity is unseen by construction in the group split, so the model must
        # price from developer, location and unit attributes alone.
        feats = [f for f in FEATURES if not (name == "unseen compounds" and f == "compound")]
        models = fit_quantiles(train, cfg["quantiles"], cfg["lgbm"], feats)
        results[name] = evaluate(test, predict_band(models, test), cfg["at_market_tolerance"])
    return results


def write_report(results: dict, cfg: dict, path: Path) -> None:
    tol = cfg["at_market_tolerance"]
    lines = [
        "# Baseline: LightGBM quantile regression",
        "",
        "Data: synthetic seed (`scripts/make_seed.py`, 5k listings, 5 cities).",
        f"Target: log cash price per m2, deflated by {cfg['monthly_inflation']:.0%} per month.",
        f"Quantiles q10/q50/q90. Market flag: listed price vs q50, within +/-{tol:.0%} = at market.",
        "",
        (
            "| split | n test | MAPE vs listed | MAPE vs fair | q10-q90 coverage | mean width "
            "| band acc | naive band acc |"
        ),
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, m in results.items():
        lines.append(
            f"| {name} | {m['n_test']} | {m['mape_listed']:.1%} | {m['mape_fair']:.1%} "
            f"| {m['coverage_q10_q90']:.1%} | {m['mean_rel_width']:.1%} "
            f"| {m['band_accuracy']:.1%} | {m['band_accuracy_naive']:.1%} |"
        )
    lines += [
        "",
        "Notes",
        "",
        "- MAPE vs listed includes the deliberate listing mispricing (about 10% sd).",
        "  MAPE vs fair uses the hidden synthetic fair price, which real data does not have.",
        "- Coverage target is 80%. Raw quantile models are not calibrated; MAPIE conformal is next.",
        "- Naive band acc = always predicting at market.",
        "- Unseen-compound error is high by design: each synthetic compound has a hidden premium",
        "  (about 15% sd) that location and developer cannot explain. Needs comps or geo indices.",
        "- Time split is the primary one (architecture.md: prices drift, no random K-fold).",
        "- MLflow logging skipped in stage 1.",
    ]
    path.parent.mkdir(exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    cfg = load_config()
    res = run(cfg)
    write_report(res, cfg, ROOT / "reports" / "baseline.md")
    for name, m in res.items():
        print(name, {k: round(v, 3) for k, v in m.items()})


if __name__ == "__main__":
    main()
