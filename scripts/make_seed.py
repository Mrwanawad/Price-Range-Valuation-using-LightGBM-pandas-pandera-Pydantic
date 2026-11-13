"""Write the synthetic seed dataset: uv run python scripts/make_seed.py"""

from prv.config import ROOT, load_config
from prv.schema import validate
from prv.seed import make_seed

cfg = load_config()
df = validate(make_seed(cfg["n_rows"], cfg["seed"]))
out = ROOT / cfg["data_path"]
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print(f"wrote {len(df)} rows -> {out}")
