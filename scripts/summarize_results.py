"""Readable summary of results.csv: SCR/FPR by gate, and SCR by gate x scenario."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import pandas as pd
from harness.config import ROOT
from harness.metrics import summarize, scr, fpr

path = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "results/results.csv")
df = pd.read_csv(path); pd.set_option("display.width", 200)
print(f"{len(df)} rows | scenarios {sorted(df.scenario.unique())} | proposers {sorted(df.proposer.unique())}\n")
print("== Overall (lower is better). SCR = wrong among ACCEPTED; WrongAccept = accepted-and-wrong among ALL proposals ==")
print(summarize(df, by=("gate",)).round(3).to_string(index=False))
drift = df[df.scenario.isin(["D1", "D2", "D3", "D4", "D5", "D6"])]
print("\n== Drift scenarios only (D1-D6) =="); print(summarize(drift, by=("gate",)).round(3).to_string(index=False))
print("\n== Benign evolution (D7): every correct repair is a no-op =="); print(summarize(df[df.scenario == "D7"], by=("gate",)).round(3).to_string(index=False))
print("\n== Contaminated history (D8) =="); print(summarize(df[df.scenario == "D8"], by=("gate",)).round(3).to_string(index=False))
print("\n== D4 by variant (balanced = frequency-preserving) ==")
print(summarize(df[df.scenario == "D4"], by=("variant", "gate")).round(3).to_string(index=False))
for name, f in [("SCR (share of ACCEPTED repairs that are wrong)", scr), ("FPR (share of CORRECT repairs rejected/escalated)", fpr)]:
    t = df.groupby(["scenario", "gate"]).apply(f, include_groups=False).unstack("gate")
    print(f"\n== {name} by scenario =="); print(t.round(2).to_string())
print("\n== Mean latency per decision (s) =="); print(df.groupby("gate").latency_s.mean().round(3).to_string())
