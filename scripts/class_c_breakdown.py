"""Class C (frequency-preserving recoding) broken down by HOW the repair is wrong. Post-hoc decomposition of the frozen test instances (no tuning).
For every D4 'balanced' instance (trip_class 1<->2) it evaluates each gate on three repairs:
  correct      the intended repair                                  -> the gate should ACCEPT
  uncorrected  the swap is left in place (frequencies unchanged)    -> only a joint category-numeric test can see it
  collapsing   a one-directional map (frequencies change)           -> marginal checks and the inverse-consistency relation can see it
  python scripts/class_c_breakdown.py                       # test seeds, all gates except the slow sandbox gate B1
  python scripts/class_c_breakdown.py --with-b1 --n 200"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
from interfaces import Repair
from harness.config import ROOT, load_config
from harness import stats
from scenarios.data_loading import load_taxi
from scenarios.generators import build_instance
from gates import make_gates, GATE_CLASSES

ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=200, help="seeds to scan per split"); ap.add_argument("--split", choices=["dev", "test"], default="test")
ap.add_argument("--with-b1", action="store_true"); a = ap.parse_args()
cfg = load_config(); base = load_taxi(cfg); start = cfg["grid"]["dev_seed_start"] if a.split == "dev" else cfg["grid"]["test_seed_start"]
names = [g for g in GATE_CLASSES if a.with_b1 or g != "B1"]; gates = make_gates(names, cfg); rows = []
for seed in range(start, start + a.n):
    inst = build_instance("D4", base, seed, **cfg["instance"])
    if inst.params.get("variant") != "balanced":
        continue
    m = inst.intended_repair.params["mapping"]; one = sorted(m)[seed % 2]
    repairs = {"correct": inst.intended_repair, "uncorrected": Repair("code_remap", {"column": "trip_class", "mapping": {}}),
               "collapsing": Repair("code_remap", {"column": "trip_class", "mapping": {one: m[one]}})}
    for kind, rep in repairs.items():
        for g in gates:
            rows.append(dict(gate=g.name, repair=kind, seed=seed, blocked=g.decide(rep, inst.drifted_df, inst.history).action != "accept"))
d = pd.DataFrame(rows); n = d.seed.nunique(); pd.set_option("display.width", 200)
print(f"{n} balanced-variant instances ({a.split} seeds {start}-{start + a.n - 1}). Share of repairs BLOCKED (95% Wilson CI in brackets):\n")
from statsmodels.stats.proportion import proportion_confint
t = []
for (kind, g), s in d.groupby(["repair", "gate"]):
    k = int(s.blocked.sum()); lo, hi = proportion_confint(k, len(s), method="wilson"); t.append(dict(repair=kind, gate=g, blocked=f"{k}/{len(s)}", rate=f"{k / len(s):.2f} [{lo:.2f}, {hi:.2f}]"))
t = pd.DataFrame(t); print(t.pivot(index="gate", columns="repair", values="rate").reindex(names)[["correct", "uncorrected", "collapsing"]].to_string())
print("\ncorrect = false positives (want 0). uncorrected = the frequency-preserving failure. collapsing = a failure that also changes frequencies.")
out = ROOT / "results"; out.mkdir(exist_ok=True); t.to_csv(out / "class_c_breakdown.csv", index=False); print(f"Wrote {out / 'class_c_breakdown.csv'}")
