import warnings
import pandas as pd
from harness.config import ROOT, load_config
from scenarios.synthetic import make_synthetic_taxi, add_derived


def load_taxi(cfg=None, allow_synthetic: bool = True) -> pd.DataFrame:
    cfg = cfg or load_config()
    p = ROOT / cfg["paths"]["taxi_parquet"]
    if p.exists():
        return add_derived(pd.read_parquet(p))
    if not allow_synthetic:
        raise FileNotFoundError(f"{p} missing - run: python scripts/make_data.py")
    warnings.warn("Real taxi sample missing; using SYNTHETIC fallback. Run scripts/make_data.py.")
    return make_synthetic_taxi(cfg["sample"]["n_rows"], cfg["seed"])
