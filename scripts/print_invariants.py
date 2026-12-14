"""Task 5 gate: print mined invariants for one table, then break each family on purpose."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness.config import load_config
from scenarios.data_loading import load_taxi
from scenarios.generators import split_batches
from invariants.miner import mine_invariants, violations

cfg = load_config()
history, clean = split_batches(load_taxi(cfg), cfg["seed"], cfg["instance"]["batch_size"], cfg["instance"]["n_history"])
invs = mine_invariants(history, cfg)
print(f"{len(invs)} invariants mined\n")
print({f: sum(i.family == f for i in invs) for f in ["dtype", "range", "null_profile", "ordering", "arithmetic"]})
for fam in ["ordering", "arithmetic", "range"]:
    print(f"--- {fam} ---")
    for i in invs:
        if i.family == fam:
            print("  ", i.describe())
print("\nSanity: invariants violated by the CLEAN batch ->", [i.name for i, _ in violations(invs, clean)] or "none (good)")
broken = clean.copy(); broken["fare_amount"] *= 100
print("After fare_amount x100 ->")
for i, r in violations(invs, broken): print("  VIOLATED:", r.message)
