"""Week 3, task 2: validate EVERY generator against ground truth, and count instances per scenario cell.
  python scripts/validate_generators.py --split dev --n 100
  python scripts/validate_generators.py --split test --n 200
Checks per instance: (1) applying the intended repair to the drifted table reproduces the clean table; (2) the drift really changed
the data (except D7, which must be unchanged); (3) the oracle's wrong repair is truly wrong; (4) history has the expected shape."""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
from harness.config import ROOT, load_config
from harness.evaluate import frames_equal
from harness.templates import apply_repair
from proposers.oracle import OracleProposer
from scenarios.data_loading import load_taxi
from scenarios.generators import ALL_SCENARIOS, build_instance, validate_instance

ap = argparse.ArgumentParser(); ap.add_argument("--split", choices=["dev", "test"], default="dev"); ap.add_argument("--n", type=int, default=100)
a = ap.parse_args()
cfg = load_config(); base = load_taxi(cfg)
start = cfg["grid"]["dev_seed_start"] if a.split == "dev" else cfg["grid"]["test_seed_start"]
rows = []
for sid in ALL_SCENARIOS:
    for seed in range(start, start + a.n):
        inst = build_instance(sid, base, seed, **cfg["instance"])
        wrong = OracleProposer(0.0, cfg["seed"]).propose(inst)
        rows.append(dict(
            scenario=sid, variant=str(inst.params.get("variant") or inst.params.get("col_a") or "-"), seed=seed,
            ground_truth_ok=validate_instance(inst),
            drift_changes_data=not frames_equal(inst.drifted_df, inst.clean_df),
            wrong_repair_is_wrong=not frames_equal(apply_repair(inst.drifted_df, wrong), inst.clean_df),
            history_ok=len(inst.history) == cfg["instance"]["n_history"] and all(len(h) == cfg["instance"]["batch_size"] for h in inst.history),
            batch_rows=len(inst.drifted_df)))
df = pd.DataFrame(rows)
df["expect_change"] = df.scenario != "D7"
df["change_ok"] = df.drift_changes_data == df.expect_change
cell = df.groupby(["scenario", "variant"]).agg(n=("seed", "count"), ground_truth_ok=("ground_truth_ok", "mean"), change_ok=("change_ok", "mean"),
                                               wrong_is_wrong=("wrong_repair_is_wrong", "mean"), history_ok=("history_ok", "mean"),
                                               min_rows=("batch_rows", "min")).reset_index()
pd.set_option("display.width", 200)
print(f"\nGenerator validation, {a.split} split, seeds {start}..{start + a.n - 1}\n"); print(cell.round(3).to_string(index=False))
bad = df[~(df.ground_truth_ok & df.change_ok & df.wrong_repair_is_wrong & df.history_ok)]
out = ROOT / "results" / f"generator_validation_{a.split}.csv"; out.parent.mkdir(exist_ok=True); cell.to_csv(out, index=False)
print(f"\nInstances failing any check: {len(bad)} of {len(df)}   (table saved to {out})")
small = cell[cell.n < 10]
if len(small):
    print("NOTE: cells with fewer than 10 instances (too small for per-variant conclusions):", [f"{r.scenario}/{r.variant}={r.n}" for r in small.itertuples()])
sys.exit(1 if len(bad) else 0)
