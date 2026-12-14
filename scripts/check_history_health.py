"""How trustworthy is the history-health escalation? (1) false escalations on CLEAN histories over many seeds; (2) what it can and cannot detect.
  python scripts/check_history_health.py --seeds 200 --test-seeds 200"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
from harness.config import ROOT, load_config
from invariants.health import history_inconsistent
from scenarios.data_loading import load_taxi
from scenarios.generators import build_instance, split_batches

ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=200); ap.add_argument("--test-seeds", type=int, default=200)
ap.add_argument("--threshold", type=float, default=10.0); a = ap.parse_args()
cfg = load_config(); base = load_taxi(cfg, allow_synthetic=False); ib = cfg["instance"]
rows = []
for name, start, n in [("dev", cfg["grid"]["dev_seed_start"], a.seeds), ("test", cfg["grid"]["test_seed_start"], a.test_seeds)]:
    flagged = 0
    for seed in range(start, start + n):
        h, _ = split_batches(base, seed, ib["batch_size"], ib["n_history"]); flagged += history_inconsistent(h, a.threshold)[0]
    rows.append(dict(experiment=f"false escalations on CLEAN histories ({name} seeds {start}-{start + n - 1})", count=flagged, of=n, rate=flagged / n))
for f in [1.5, 2, 3, 5, 8, 10, 12, 20, 100]:
    hit = 0; N = 60
    for seed in range(N):
        h, _ = split_batches(base, seed, ib["batch_size"], ib["n_history"]); h = [x.copy() for x in h]
        for x in h[len(h) // 2:]:
            x["fare_amount"] = x["fare_amount"] * f
        hit += history_inconsistent(h, a.threshold)[0]
    rows.append(dict(experiment=f"contamination x{f} (later half of history) detected", count=hit, of=N, rate=hit / N))
d = pd.DataFrame(rows); pd.set_option("display.width", 200, "display.max_colwidth", 90)
print(f"threshold = {a.threshold}\n"); print(d.round(3).to_string(index=False))
(ROOT / "results").mkdir(exist_ok=True); d.to_csv(ROOT / "results" / "history_health_check.csv", index=False)
print("\nReading: the check protects against GROSS scale contamination only. D8 uses x100 / x1000, so it cannot show the limits; the sweep does.")
