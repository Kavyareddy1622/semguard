"""WEEK 2 GATE (Dec 10): run >=4 scenarios against >=4 gates and write results.csv.
  python scripts/run_grid.py                       # all 8 scenarios, 7 gates, 20 seeds, dev split
  python scripts/run_grid.py --n 5 --workers 4     # quick, parallel
  python scripts/run_grid.py --split test --n 200  # (Week 4, after thresholds are frozen)"""
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness.config import ROOT
from harness.grid import run_grid
from harness.metrics import summarize
from scenarios.generators import ALL_SCENARIOS
from gates import GATE_CLASSES

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=ALL_SCENARIOS)
    ap.add_argument("--gates", nargs="+", default=list(GATE_CLASSES))
    ap.add_argument("--n", type=int, default=20, help="instances per scenario")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results/results.csv")
    a = ap.parse_args()
    df = run_grid(a.scenarios, a.n, a.split, a.gates, workers=a.workers)
    out = ROOT / a.out; out.parent.mkdir(parents=True, exist_ok=True); df.to_csv(out, index=False)
    print(f"\nWrote {out} ({len(df)} rows)")
    if df.attrs.get("failures"):
        print(f"WARNING: {len(df.attrs['failures'])} task(s) failed and are MISSING from the results, e.g. {df.attrs['failures'][0]}")
    print()
    print(summarize(df, by=("gate",)).round(3).to_string(index=False))
