
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from scenarios.data_loading import load_taxi
from scenarios.generators import build_instance

base = load_taxi()
threshold = 10.0
alarms = []

for scenario in [f"D{i}" for i in range(1, 9)]:
    for seed in range(20):
        inst = build_instance(
            scenario, base, seed,
            batch_size=2000, n_history=4
        )

        for col in inst.history[0].columns:
            if inst.history[0][col].dtype.kind not in "fi":
                continue

            values = []
            for batch in inst.history:
                x = pd.to_numeric(batch[col], errors="coerce").dropna()
                x = x.abs()
                if len(x) < 50:
                    values = []
                    break

                q = float(x.quantile(0.90))
                if not np.isfinite(q) or q <= 1e-12:
                    values = []
                    break
                values.append(q)

            if len(values) != 4:
                continue

            ratio = max(values) / min(values)

            if ratio > threshold:
                alarms.append((scenario, seed, col, ratio))

print("Historical scale alarms:", len(alarms))
for scenario, seed, col, ratio in alarms:
    print(
        f"{scenario} seed={seed:2d} "
        f"column={col:25s} ratio={ratio:.3f}"
    )

print("\nAlarm counts by scenario:")
for scenario in [f"D{i}" for i in range(1, 9)]:
    count = sum(a[0] == scenario for a in alarms)
    print(f"{scenario}: {count}/20")
