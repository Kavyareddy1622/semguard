import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from scipy.optimize import nnls
from harness.config import load_config
from scenarios.data_loading import load_taxi

cfg = load_config()
df = load_taxi(cfg, allow_synthetic=False)
comps = ["fare_amount", "extra", "mta_tax", "tip_amount", "tolls_amount",
         "improvement_surcharge", "congestion_surcharge", "airport_fee"]
X = df[comps].fillna(0).to_numpy(); y = df["total_amount"].to_numpy()
coef, _ = nnls(X, y)
print("nnls coefficients (want ~1.0 each):")
for c, k in zip(comps, coef): print(f"  {c:24s} {k:.3f}")
resid = np.abs(y - X.sum(axis=1))
print(f"\nrows where total == sum of components (|diff|<0.01): {(resid < 0.01).mean():.1%}")
print(f"rows with |diff| < 1.0: {(resid < 1.0).mean():.1%}")
df["diff"] = y - X.sum(axis=1)
bad = df[resid >= 0.01]
print("\nmismatch rows by payment_type:\n", bad.payment_type.value_counts().head())
print("\ncommon diffs:\n", bad["diff"].round(2).value_counts().head(8))
print("\nmismatch rate by congestion_surcharge null:\n", df.assign(bad=resid >= 0.01).groupby(df.congestion_surcharge.isna()).bad.mean())