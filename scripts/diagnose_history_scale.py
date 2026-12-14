
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from scenarios.data_loading import load_taxi
from scenarios.generators import build_instance


base = load_taxi()

print("Dataset loaded:", base.shape)
print("\nComparing D7 and D8 historical batches")
print("-" * 85)

results = []

for seed in range(20):
    d7 = build_instance("D7", base, seed, batch_size=2000, n_history=4)
    d8 = build_instance("D8", base, seed, batch_size=2000, n_history=4)

    col = d8.params["column"]
    factor = d8.params["factor"]

    def q90(batch):
        values = pd.to_numeric(batch[col], errors="coerce").dropna()
        return float(values.quantile(0.90)) if len(values) else np.nan

    d7_values = [q90(batch) for batch in d7.history]
    d8_values = [q90(batch) for batch in d8.history]

    d7_ratio = (
        np.median(d7_values[2:]) / np.median(d7_values[:2])
        if np.median(d7_values[:2]) != 0 else np.nan
    )

    d8_ratio = (
        np.median(d8_values[2:]) / np.median(d8_values[:2])
        if np.median(d8_values[:2]) != 0 else np.nan
    )

    results.append({
        "seed": seed,
        "column": col,
        "factor": factor,
        "D7_ratio": d7_ratio,
        "D8_ratio": d8_ratio,
    })

    print(
        f"Seed {seed:2d} | {col:25s} | "
        f"factor={factor:4d} | "
        f"D7 ratio={d7_ratio:9.3f} | "
        f"D8 ratio={d8_ratio:9.3f}"
    )

df = pd.DataFrame(results)

print("\nSUMMARY")
print("-" * 85)
print("D7 median ratio:", round(df["D7_ratio"].median(), 3))
print("D8 median ratio:", round(df["D8_ratio"].median(), 3))
print("D8 minimum ratio:", round(df["D8_ratio"].min(), 3))
print("D8 maximum ratio:", round(df["D8_ratio"].max(), 3))
