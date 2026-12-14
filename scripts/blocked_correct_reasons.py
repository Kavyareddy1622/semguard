"""Why does a gate block CORRECT repairs? Groups the reasons per gate and scenario (reads a grid CSV).
  python scripts/blocked_correct_reasons.py                         # results/results_test.csv
  python scripts/blocked_correct_reasons.py results/results.csv --gates B1 B3"""
import argparse, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from harness.config import ROOT

ap = argparse.ArgumentParser(); ap.add_argument("csv", nargs="?", default="results/results_test.csv"); ap.add_argument("--gates", nargs="+", default=None)
ap.add_argument("--exclude-scenarios", nargs="+", default=["D8"], help="D8 is blocked/escalated by design (contaminated history)"); a = ap.parse_args()
d = pd.read_csv(ROOT / a.csv); d = d[~d.scenario.isin(a.exclude_scenarios)]
x = d[d.repair_correct.astype(bool) & (d.action != "accept")].drop_duplicates(["gate", "scenario", "seed", "reason"])   # one row per instance, not per oracle accuracy
x = x.assign(reason=x.reason.map(lambda r: re.sub(r"\s*\(.*?\)", "", re.sub(r"\d+(\.\d+)?%", "#%", str(r)))[:90]))
if a.gates:
    x = x[x.gate.isin(a.gates)]
n_inst = d.groupby(["scenario", "seed"]).ngroups
print(f"{n_inst} instances (scenarios {sorted(d.scenario.unique())}); correct repairs blocked, counted once per instance:\n")
for g, sub in x.groupby("gate"):
    print(f"{g}: {sub.groupby(['scenario', 'seed']).ngroups} instances ({sub.groupby(['scenario', 'seed']).ngroups / n_inst:.1%})")
    print("   by scenario:", sub.groupby("scenario").size().to_dict())
    for r, c in sub.reason.value_counts().head(6).items():
        print(f"   {c:4d} x {r}")
if x.empty:
    print("No correct repair was blocked.")
