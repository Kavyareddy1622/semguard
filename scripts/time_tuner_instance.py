"""Diagnostic: time every tuner configuration on ONE real-data instance (single process) and print each one as it finishes,
so a slow or hanging configuration is visible immediately.
  python scripts/time_tuner_instance.py D1            # expect roughly 1-3 minutes
  python scripts/time_tuner_instance.py D1 4          # second argument = number of workers you plan to use (for the estimate)"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import warnings; warnings.filterwarnings("ignore")
import tune_thresholds as t
from harness.config import load_config
from scenarios.data_loading import load_taxi
from scenarios.generators import build_instance
from proposers.oracle import OracleProposer
from gates import make_gates

sid = sys.argv[1] if len(sys.argv) > 1 else "D1"; workers = int(sys.argv[2]) if len(sys.argv) > 2 else 4
cfg = load_config(); print("loading data...", flush=True); base = load_taxi(cfg, allow_synthetic=False)
plan = [(f"{g}|default", g, {}) for g in ["SemGuard", "B2", "B3", "B4"]]
for g, sec, key, vals in t.SPECS:
    for v in vals:
        if v != cfg[sec][key]:
            plan.append((f"{g}|{sec}.{key}={v}", g, {(sec, key): v}))
inst = build_instance(sid, base, 20, **cfg["instance"])
good, bad = inst.intended_repair, OracleProposer(0.0, cfg["seed"]).propose(inst)
print(f"{sid}: timing {len(plan)} configurations on one instance (single process)\n", flush=True)
T0, res = time.time(), []
for i, (label, gate, over) in enumerate(plan, 1):
    t0 = time.time(); g = make_gates([gate], t.with_overrides(cfg, over))[0]
    g.decide(good, inst.drifted_df, inst.history); g.decide(bad, inst.drifted_df, inst.history)
    res.append((time.time() - t0, label)); print(f"  [{i:2d}/{len(plan)}] {res[-1][0]:6.1f}s  {label}", flush=True)
tot = time.time() - T0
print(f"\nTotal for ONE instance: {tot:.0f}s. Full tuning phase 1 = 96 instances -> about {tot * 96 / workers / 60:.0f} minutes with {workers} workers "
      f"(D8 instances are faster, so this is a slight overestimate).")
print("Slowest:", [(l, round(s, 1)) for s, l in sorted(res, reverse=True)[:3]])
